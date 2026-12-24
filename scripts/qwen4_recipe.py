#!/usr/bin/env python3
"""Generate a per-tensor quantisation recipe for Qwen4-35B-A3B (llama.cpp `qwen4exp`).

The point of a recipe rather than a uniform quant: the tensors in this model have wildly
different sensitivity, and the routed experts hold almost all the bytes. Putting the dense
path at Q6_K costs a few hundred MB and protects the parts that break first; pushing the
expert pool down to IQ2/IQ3 is what makes the model fit an 8 GB card.

Emits both a `llama-quantize --tensor-type-file` and a byte budget split into the two pools
that actually matter on this hardware:

  resident  -- dense path + router + shared expert: wants to live in VRAM
  streamed  -- routed experts + PLE/Engram: read from RAM/NVMe per token

Usage:
  ./qwen4_recipe.py model-BF16.gguf                      # default 8 GB / 16 GB target
  ./qwen4_recipe.py model-BF16.gguf --vram 6 --ram 9
  ./qwen4_recipe.py model-BF16.gguf --experts IQ2_XXS --dense Q6_K
  ./qwen4_recipe.py --self-test
"""

import argparse
import struct
import sys

# GGML type ids -> (name, block elements, bytes per block)
TYPE_INFO = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17),
}

# Bytes per weight for each candidate type, used for budgeting before quantize runs.
BPW = {}
for _id, (_n, _bs, _bytes) in TYPE_INFO.items():
    BPW[_n] = _bytes / _bs


def family_of(name: str) -> str:
    """Group a tensor name into a family that shares a quant type."""
    n = name
    if n.endswith("_exps.weight") or "_exps." in n:
        if "gate_exps" in n or "up_exps" in n:
            return "experts_gate_up"
        if "down_exps" in n:
            return "experts_down"
        return "experts_gate_up"
    if "shexp" in n:
        return "shared_expert"
    if "gate_inp" in n or "exp_probs_b" in n:
        return "router"
    if "per_layer_token_embd" in n or n.startswith("ple_") or n.startswith("ple.") or "engram" in n:
        return "engram"
    if "token_embd" in n or n.startswith("output."):
        return "embed_head"
    if "norm" in n:
        return "norm"
    if "attn_" in n:
        return "attn"
    if any(k in n for k in ("ssm_", "gdn", "conv1d", "time_mix", "shortconv")):
        return "recurrent"
    if "ffn_" in n:
        return "ffn_dense"
    return "other"


# Default recipe. Dense path high, expert pool low, engram separate.
DEFAULT = {
    "attn": "Q6_K",
    "recurrent": "Q6_K",
    "router": "Q8_0",
    "shared_expert": "Q6_K",
    "ffn_dense": "Q6_K",
    "norm": "F32",
    "embed_head": "Q6_K",
    "engram": "Q8_0",  # TensorFold keeps the PLE table host-backed at int8; it is 35% of the model
    "experts_gate_up": "IQ3_XXS",
    "experts_down": "IQ3_XXS",
    "other": "Q6_K",
}

# Dense hybrid (Qwen3.8-27B, arch `qwen35`): no routed experts and no PLE table, so the
# budget is one pool. Tuned for a 16 GB-RAM box: the wide FFN carries the 27B and takes the
# cut, while attention, GDN/SSM, embed/head and norms stay high. Lands near 3.4 bpw, i.e.
# what the popular "Q3_K_XL" ladder entry is doing.
DENSE = {
    "attn": "Q5_K",
    "recurrent": "Q5_K",
    "router": "Q5_K",
    "shared_expert": "Q5_K",
    "ffn_dense": "Q3_K",
    "norm": "F32",
    "embed_head": "Q5_K",
    "engram": "Q5_K",
    "experts_gate_up": "Q3_K",
    "experts_down": "Q3_K",
    "other": "Q5_K",
}

STREAMED = {"experts_gate_up", "experts_down", "engram"}


def pick_profile(tensors):
    """MoE with a routed-expert pool vs a plain dense hybrid."""
    if any("_exps." in n or n.endswith("_exps.weight") for n, _d, _t in tensors):
        return "qwen4", DEFAULT
    return "qwen35-dense", DENSE


def read_gguf_tensors(path):
    """Minimal GGUF v2/v3 header read: returns [(name, dims, ggml_type_id)]."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version, n_tensors, kv_count = struct.unpack("<IQQ", fh.read(20))
        if version not in (2, 3):
            raise SystemExit(f"{path}: unsupported GGUF version {version}")

        def rd_str():
            (ln,) = struct.unpack("<Q", fh.read(8))
            return fh.read(ln).decode("utf-8", "replace")

        # Skip metadata: type-tagged KV pairs.
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                 10: 8, 11: 8, 12: 8}

        def skip_value(t):
            if t == 8:
                rd_str()
            elif t == 9:
                (at,) = struct.unpack("<I", fh.read(4))
                (n,) = struct.unpack("<Q", fh.read(8))
                for _ in range(n):
                    skip_value(at)
            elif t in sizes:
                fh.read(sizes[t])
            else:
                raise SystemExit(f"unknown GGUF metadata type {t}")

        for _ in range(kv_count):
            rd_str()
            (t,) = struct.unpack("<I", fh.read(4))
            skip_value(t)

        out = []
        for _ in range(n_tensors):
            name = rd_str()
            (n_dims,) = struct.unpack("<I", fh.read(4))
            dims = struct.unpack("<" + "Q" * n_dims, fh.read(8 * n_dims))
            (t,) = struct.unpack("<I", fh.read(4))
            fh.read(8)  # offset
            out.append((name, dims, t))
        return out


def tensor_count(name, dims):
    n = 1
    for d in dims:
        n *= d
    return n


def assign(tensors, per_family):
    """Return [(name, family, n_params, type)] with a type per tensor."""
    rows = []
    for name, dims, _t in tensors:
        fam = family_of(name)
        rows.append((name, fam, tensor_count(name, dims), per_family[fam]))
    return rows


def budget(rows):
    """Bytes per pool."""
    res_b = stre_b = res_p = stre_p = 0
    for _name, fam, n, ty in rows:
        b = int(n * BPW[ty])
        if fam in STREAMED:
            stre_b += b
            stre_p += n
        else:
            res_b += b
            res_p += n
    return res_b, stre_b, res_p, stre_p


def gib(b):
    return b / (1024 ** 3)


def self_test():
    """Exercise family mapping and budgeting on a synthetic Qwen4-shaped tensor list."""
    H, V, L, E, F = 2048, 248320, 40, 256, 512  # hidden, vocab, layers, experts, moe-ff
    tensors = [
        ("token_embd.weight", (H, V), 0),
        ("output.weight", (H, V), 0),
        ("per_layer_token_embd.weight", (128, 160003584), 0),
    ]
    # Names and shapes below are taken verbatim from llama.cpp's convert.log for
    # Qwen/Qwen4-35B-A3B (ggml-org/Qwen4-35B-A3B), so this fixture tracks the real file.
    want = {
        "token_embd": "embed_head",
        "output": "embed_head",
        "per_layer_token_embd": "engram",
        "ple_key": "engram",
        "ple_value": "engram",
        "ple_norm_query": "engram",
        "ple_norm_conv": "engram",
        "hc_attn_norm": "norm",
        "hc_ffn_norm": "norm",
        "q_norm": "norm",
        "k_norm": "norm",
        "ssm_norm": "norm",
        "hc_attn_up": "attn",
        "hc_attn_down_inject": "attn",
        "attn_qkv_gate": "attn",
        "attn_qkv": "attn",
        "attn_output": "attn",
        "attn_q": "attn",
        "attn_k": "attn",
        "attn_v": "attn",
        "ssm_out": "recurrent",
        "ssm_beta_alpha": "recurrent",
        "ffn_gate_inp": "router",
        "ffn_gate_inp_shexp": "shared_expert",
        "ffn_gate_shexp": "shared_expert",
        "ffn_up_shexp": "shared_expert",
        "ffn_down_shexp": "shared_expert",
        "hc_ffn_up": "ffn_dense",
        "hc_ffn_down_inject": "ffn_dense",
        "ffn_gate_exps": "experts_gate_up",
        "ffn_up_exps": "experts_gate_up",
        "ffn_down_exps": "experts_down",
    }
    shapes = {
        "hc_attn_norm": (4 * H,), "hc_ffn_norm": (4 * H,), "q_norm": (128,),
        "k_norm": (128,), "ssm_norm": (H,),
        "hc_attn_up": (256, 8192), "hc_attn_down_inject": (256, 8192),
        "attn_qkv_gate": (H, 6 * H), "attn_qkv": (H, 2 * H), "attn_output": (2 * H, H),
        "attn_q": (H, 2 * H), "attn_k": (H, 512), "attn_v": (H, 512),
        "ssm_out": (2 * H, H), "ssm_beta_alpha": (H, 32),
        "ffn_gate_inp": (H, E), "ffn_gate_inp_shexp": (H, E),
        "ffn_gate_shexp": (H, F), "ffn_up_shexp": (H, F), "ffn_down_shexp": (F, H),
        "hc_ffn_up": (256, 8192), "hc_ffn_down_inject": (256, 8192),
        "ffn_gate_exps": (H, F, E), "ffn_up_exps": (H, F, E), "ffn_down_exps": (F, H, E),
    }

    for layer in range(L):
        for suffix, dims in shapes.items():
            tensors.append((f"blk.{layer}.{suffix}.weight", dims, 0))

    for name, _dims, _t in tensors:
        suffix = name.removesuffix(".weight").split(".", 2)[-1]
        assert suffix in want, f"{name}: no expected family declared"
        got = family_of(name)
        assert got == want[suffix], f"{name}: family {got} != {want[suffix]}"
    print(f"  family mapping: {len(tensors)} tensors ok")

    rows = assign(tensors, DEFAULT)
    res_b, stre_b, res_p, stre_p = budget(rows)
    assert res_b > 0 and stre_b > 0
    assert stre_b > res_b, "experts should dominate the byte budget"
    print(f"  budget: resident {gib(res_b):.2f} GiB / streamed {gib(stre_b):.2f} GiB")
    print(f"  params: resident {res_p/1e9:.2f}B / streamed {stre_p/1e9:.2f}B")

    # A tighter expert type must shrink the streamed pool and nothing else.
    tight = dict(DEFAULT, experts_gate_up="IQ2_XXS", experts_down="IQ2_XXS")
    res_b2, stre_b2, _, _ = budget(assign(tensors, tight))
    assert res_b2 == res_b, "lowering expert precision must not move the resident pool"
    assert stre_b2 < stre_b, "IQ2_XXS should be smaller than IQ3_XXS"
    print(f"  IQ2_XXS experts: streamed {gib(stre_b2):.2f} GiB (was {gib(stre_b):.2f})")

    # Norms must never be quantised away.
    for _n, fam, _c, ty in rows:
        if fam == "norm":
            assert ty == "F32", "norms stay F32"
    print("  norms pinned to F32: ok")

    # Qwen3.8-27B (arch qwen35) is dense: no expert pool, so the generator must not apply
    # the expert recipe. Names from llama.cpp's convert.log for Qwen/Qwen3.8-27B.
    q38 = [
        ("token_embd.weight", (5120, 248320), 0),
        ("blk.0.attn_norm.weight", (5120,), 0),
        ("blk.0.attn_qkv.weight", (5120, 12288), 0),
        ("blk.0.attn_qkv_gate.weight", (5120, 16384), 0),
        ("blk.0.attn_gate.weight", (5120, 6144), 0),
        ("blk.0.ssm_conv1d.weight", (4, 10240), 0),
        ("blk.0.ssm_out.weight", (6144, 5120), 0),
        ("blk.0.ffn_gate.weight", (5120, 17408), 0),
        ("blk.0.ffn_up.weight", (5120, 17408), 0),
        ("blk.0.ffn_down.weight", (17408, 5120), 0),
        ("blk.0.attn_q_norm.weight", (256,), 0),
    ]
    name, prof = pick_profile(q38)
    assert name == "qwen35-dense", name
    assert prof["ffn_dense"] == "Q3_K", prof["ffn_dense"]
    fams = {family_of(n) for n, _d, _t in q38}
    assert "experts_gate_up" not in fams, "no tensor of a dense model may map to the expert family"
    print(f"  dense profile picked: {name}, families {sorted(fams)}")
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", nargs="?")
    ap.add_argument("--vram", type=float, default=6.0, help="GiB for the resident pool")
    ap.add_argument("--ram", type=float, default=9.0, help="GiB for the streamed pool")
    ap.add_argument("--experts", default=None, help="override routed-expert type")
    ap.add_argument("--dense", default=None, help="override dense-path type")
    ap.add_argument("--engram", default=None, help="override PLE/Engram type")
    ap.add_argument("--model", choices=("auto", "qwen4", "qwen35-dense"), default="auto")
    ap.add_argument("--out", default="tensor_types.txt")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return
    if not a.gguf:
        ap.error("need a GGUF path (or --self-test)")

    detected, base = pick_profile(tensors)
    if a.model != "auto":
        detected = a.model
        base = DEFAULT if a.model == "qwen4" else DENSE
    per_family = dict(base)
    print(f"profile: {detected}")
    if a.experts:
        per_family["experts_gate_up"] = a.experts
        per_family["experts_down"] = a.experts
    if a.dense:
        for fam in ("attn", "recurrent", "shared_expert", "ffn_dense", "embed_head", "other"):
            per_family[fam] = a.dense
    if a.engram:
        per_family["engram"] = a.engram

    tensors = read_gguf_tensors(a.gguf)
    rows = assign(tensors, per_family)
    res_b, stre_b, res_p, stre_p = budget(rows)

    print(f"{len(rows)} tensors from {a.gguf}")
    for fam in DEFAULT:
        n = sum(1 for r in rows if r[1] == fam)
        if n:
            p = sum(r[2] for r in rows if r[1] == fam)
            print(f"  {fam:<18} {n:>4} tensors {p/1e9:>6.2f}B  -> {per_family[fam]}")

    room = a.vram if detected != "qwen4" else a.vram
    print(f"\nresident pool : {gib(res_b):>6.2f} GiB  (budget {room:.1f}) {'' if gib(res_b) <= room else '  OVER'}")
    print(f"streamed pool : {gib(stre_b):>6.2f} GiB  (budget {a.ram:.1f}) {'' if gib(stre_b) <= a.ram else '  OVER'}")
    total = gib(res_b + stre_b)
    print(f"total file    : {total:>6.2f} GiB")

    with open(a.out, "w") as fh:
        for name, fam, _n, ty in rows:
            fh.write(f"{name}={ty}\n")
    print(f"\nwrote {a.out} — feed it to:")
    print(f"  llama-quantize --imatrix <imatrix.gguf> --tensor-type-file {a.out} "
          f"{a.gguf} model-Q4_K 16")
    if gib(res_b) > a.vram:
        print("\nresident pool exceeds the VRAM budget: lower --dense or --engram")
        sys.exit(1)


if __name__ == "__main__":
    main()
