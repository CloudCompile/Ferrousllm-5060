## Summary
Describe what this Pull Request changes, why it's needed, and which roadmap issue (if any, e.g. `Closes #4`) it addresses.

## Platform Tested
- [ ] Windows x86-64 (MSVC + CUDA)
- [ ] Linux x86-64 (GCC/Clang + CUDA)

## Checklist
- [ ] Zero external Cargo crates added (`Cargo.toml` stays 100% dependency-free)
- [ ] `cargo build --release` builds with 0 warnings and 0 errors
- [ ] `cargo test --release -- --nocapture` passes 100% of unit tests
- [ ] Verified live inference output coherence & parity on at least one real `.gguf` model (if touching engine/kernel/quant code)
- [ ] Safe RAM/VRAM OS headroom preserved (no OOM or runaway swap thrashing on 4 GB VRAM / 16 GB RAM laptops)

## Verification / Benchmark Evidence
Paste `cargo test` summary and Before vs. After `bench` / parity output here.
