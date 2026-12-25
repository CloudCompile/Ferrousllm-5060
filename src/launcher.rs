//! One-window launcher: serves a local page with a Start button and live run stats.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct State {
    running: bool,
    text: String,
    log: Vec<String>,
    prefill_tps: f32,
    decode_tps: f32,
    prompt_tokens: usize,
    decode_tokens: usize,
    error: String,
}

type Shared = Arc<Mutex<State>>;

pub fn run(default_model: &str, port: u16) -> Result<(), String> {
    let state: Shared = Arc::new(Mutex::new(State::default()));
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("launcher: cannot bind 127.0.0.1:{port}: {e}"))?;
    println!("[launcher] open http://127.0.0.1:{port} in a browser");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let st = Arc::clone(&state);
                let model = default_model.to_string();
                std::thread::spawn(move || {
                    let _ = handle(s, st, &model);
                });
            }
            Err(e) => eprintln!("[launcher] accept: {e}"),
        }
    }
    Ok(())
}

fn read_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") && head.len() < 65536 {
        let n = stream.read(&mut byte).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut it = first.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let target = it.next().unwrap_or("/").to_string();
    let mut len = 0usize;
    for l in lines {
        if let Some(v) = l.strip_prefix("Content-Length:") {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, target, String::from_utf8_lossy(&body).into_owned()))
}

fn reply(stream: &mut TcpStream, ctype: &str, body: &str) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn form_get(body: &str, key: &str) -> Option<String> {
    for pair in body.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(percent_decode(v));
            }
        }
    }
    None
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("00");
                out.push(u8::from_str_radix(hex, 16).unwrap_or(b' '));
                i += 2;
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn state_json(st: &State) -> String {
    let log: Vec<String> = st.log.iter().map(|l| format!("\"{}\"", json_escape(l))).collect();
    format!(
        "{{\"running\":{},\"prefill_tps\":{:.3},\"decode_tps\":{:.3},\"prompt_tokens\":{},\"decode_tokens\":{},\"text\":\"{}\",\"error\":\"{}\",\"log\":[{}]}}",
        st.running,
        st.prefill_tps,
        st.decode_tps,
        st.prompt_tokens,
        st.decode_tokens,
        json_escape(&st.text),
        json_escape(&st.error),
        log.join(",")
    )
}

fn parse_stats(line: &str, st: &mut State) {
    if line.contains("Prompt Eval") {
        if let Some(tps) = line.split("=>").nth(1) {
            st.prefill_tps = tps.trim().split_whitespace().next().unwrap_or("0").parse().unwrap_or(0.0);
        }
        if let Some(tok) = line.split("tok in").next() {
            st.prompt_tokens = tok.trim().parse().unwrap_or(0);
        }
    }
    if line.contains("Decode") && line.contains("=>") {
        if let Some(tps) = line.split("=>").nth(1) {
            st.decode_tps = tps.trim().split_whitespace().next().unwrap_or("0").parse().unwrap_or(0.0);
        }
        if let Some(tok) = line.split("tok in").next() {
            st.decode_tokens = tok.trim().parse().unwrap_or(0);
        }
    }
}

fn handle(mut stream: TcpStream, state: Shared, default_model: &str) -> Result<(), String> {
    let (method, target, body) = read_request(&mut stream)?;
    let path = target.split('?').next().unwrap_or("/");
    match (method.as_str(), path) {
        ("GET", "/") => {
            let m = default_model.replace('"', "&quot;").replace('<', "&lt;");
            let page = PAGE.replace("id=\"model\" value=\"\"", &format!("id=\"model\" value=\"{m}\""));
            reply(&mut stream, "text/html; charset=utf-8", &page)
        }
        ("GET", "/state") => {
            let st = state.lock().map_err(|e| e.to_string())?;
            let j = state_json(&st);
            drop(st);
            reply(&mut stream, "application/json", &j);
        }
        ("POST", "/run") => {
            let model = form_get(&body, "model").filter(|m| !m.trim().is_empty()).unwrap_or_else(|| default_model.to_string());
            let prompt = form_get(&body, "prompt").unwrap_or_default();
            let max_tokens = form_get(&body, "max").unwrap_or_else(|| "64".into());
            let ctx = form_get(&body, "ctx").unwrap_or_else(|| "4096".into());
            let temp = form_get(&body, "temp").unwrap_or_else(|| "0.7".into());
            match spawn_run(&state, &model, &prompt, &max_tokens, &ctx, &temp) {
                Ok(()) => reply(&mut stream, "application/json", "{\"ok\":true}"),
                Err(e) => reply(&mut stream, "application/json", &format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e))),
            }
        }
        ("POST", "/stop") => {
            if let Ok(mut st) = state.lock() {
                st.running = false;
            }
            reply(&mut stream, "application/json", "{\"ok\":true}");
        }
        _ => reply(&mut stream, "text/plain", "not found"),
    }
    Ok(())
}

fn spawn_run(state: &Shared, model: &str, prompt: &str, max: &str, ctx: &str, temp: &str) -> Result<(), String> {
    {
        let mut st = state.lock().map_err(|e| e.to_string())?;
        if st.running {
            return Err("a run is already in progress".into());
        }
        st.running = true;
        st.text.clear();
        st.log.clear();
        st.error.clear();
        st.prefill_tps = 0.0;
        st.decode_tps = 0.0;
        st.prompt_tokens = 0;
        st.decode_tokens = 0;
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut child = Command::new(exe)
        .arg("run")
        .arg("--model")
        .arg(model)
        .arg("--prompt")
        .arg(prompt)
        .arg("--max-tokens")
        .arg(max)
        .arg("--ctx")
        .arg(ctx)
        .arg("--temp")
        .arg(temp)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn failed: {e}"))?;

    let out = child.stdout.take().ok_or("no stdout")?;
    let err = child.stderr.take().ok_or("no stderr")?;

    let st_out = Arc::clone(state);
    std::thread::spawn(move || {
        let mut r = BufReader::new(out);
        let mut buf = [0u8; 4096];
        loop {
            match r.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Ok(mut st) = st_out.lock() {
                        st.text.push_str(&String::from_utf8_lossy(&buf[..n]));
                    }
                }
            }
        }
    });

    let st_err = Arc::clone(state);
    std::thread::spawn(move || {
        let r = BufReader::new(err);
        for line in r.lines() {
            let Ok(line) = line else { break };
            if let Ok(mut st) = st_err.lock() {
                parse_stats(&line, &mut st);
                st.log.push(line);
                if st.log.len() > 400 {
                    st.log.remove(0);
                }
            }
        }
    });

    let st_wait = Arc::clone(state);
    std::thread::spawn(move || {
        let status = child.wait();
        if let Ok(mut st) = st_wait.lock() {
            st.running = false;
            if let Ok(s) = status {
                if !s.success() {
                    st.error = format!("engine exited with {s}");
                }
            }
        }
    });
    Ok(())
}

const PAGE: &str = r##"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Ferrous LLM</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#0d1117;color:#e6edf3;font:14px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:20px;margin:0 0 18px;font-weight:600;letter-spacing:.2px}
.card{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:16px;margin-bottom:14px}
label{display:block;font-size:12px;color:#8b949e;margin:10px 0 4px;text-transform:uppercase;letter-spacing:.6px}
input,textarea{width:100%;background:#0d1117;border:1px solid #30363d;border-radius:8px;color:#e6edf3;padding:9px 11px;font:inherit}
textarea{min-height:70px;resize:vertical}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
button{background:#238636;border:none;border-radius:8px;color:#fff;font-weight:600;font-size:15px;padding:12px 22px;cursor:pointer}
button.ghost{background:#21262d;border:1px solid #30363d;color:#e6edf3;font-weight:500;padding:8px 14px;font-size:13px}
button:disabled{opacity:.5;cursor:default}
.actions{display:flex;gap:10px;align-items:center;margin-top:16px}
.out{white-space:pre-wrap;min-height:110px;font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:12px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.tile{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:14px}
.tile .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .k{font-size:11px;color:#8b949e;text-transform:uppercase;letter-spacing:.7px;margin-top:2px}
.dot{width:8px;height:8px;border-radius:50%;background:#3fb950;display:inline-block;margin-right:7px}
.dot.idle{background:#484f58}
pre.log{margin:0;max-height:180px;overflow:auto;font:12px/1.5 ui-monospace,Menlo,monospace;color:#8b949e;white-space:pre-wrap}
</style></head><body><div class="wrap">
<h1><span id="dot" class="dot idle"></span>Ferrous LLM</h1>
<div class="tiles">
  <div class="tile"><div class="v" id="pf">0.00</div><div class="k">Prefill tok/s</div></div>
  <div class="tile"><div class="v" id="dc">0.00</div><div class="k">Decode tok/s</div></div>
  <div class="tile"><div class="v" id="pt">0</div><div class="k">Prompt tokens</div></div>
  <div class="tile"><div class="v" id="dt">0</div><div class="k">Decoded tokens</div></div>
</div>
<div class="card">
  <label for="model">Model (GGUF path)</label>
  <input id="model" value="">
  <label for="prompt">Prompt</label>
  <textarea id="prompt">The capital of France is</textarea>
  <div class="row">
    <div><label for="max">Max tokens</label><input id="max" value="64"></div>
    <div><label for="ctx">Context</label><input id="ctx" value="4096"></div>
    <div><label for="temp">Temperature</label><input id="temp" value="0.7"></div>
  </div>
  <div class="actions">
    <button id="go">Run</button>
    <button id="stop" class="ghost">Stop</button>
    <span id="hint" style="color:#8b949e;font-size:13px"></span>
  </div>
</div>
<div class="card"><label>Output</label><div id="out" class="out"></div></div>
<div class="card"><label>Engine log</label><pre id="log" class="log"></pre></div>
</div>
<script>
const $ = (id) => document.getElementById(id);
let poll;
async function tick(){
  try{
    const s = await (await fetch('/state')).json();
    $('pf').textContent = s.prefill_tps.toFixed(2);
    $('dc').textContent = s.decode_tps.toFixed(2);
    $('pt').textContent = s.prompt_tokens;
    $('dt').textContent = s.decode_tokens;
    $('out').textContent = s.text;
    $('log').textContent = s.log.slice(-24).join('\n');
    $('dot').className = 'dot' + (s.running ? '' : ' idle');
    $('go').disabled = s.running;
    $('hint').textContent = s.running ? 'running…' : (s.error || '');
  }catch(e){}
}
$('go').onclick = async () => {
  const body = new URLSearchParams({
    model: $('model').value, prompt: $('prompt').value,
    max: $('max').value, ctx: $('ctx').value, temp: $('temp').value
  });
  $('out').textContent = ''; $('hint').textContent = 'starting…';
  const r = await (await fetch('/run', {method:'POST', body})).json();
  if(!r.ok) $('hint').textContent = r.error || 'failed';
};
$('stop').onclick = () => fetch('/stop', {method:'POST'});
tick(); setInterval(tick, 400);
</script></body></html>"##;
