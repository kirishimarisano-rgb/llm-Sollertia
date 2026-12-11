"""
Sollertia Local Chat Web UI (Zero External Web Dependencies — Pure Python http.server + SSE Streaming).
Runs Sollertia-Apex-v3 / Apex-v4 on your laptop's NVIDIA Quadro T1000 (4GB VRAM) or CPU
with real-time token streaming, multi-turn conversation history, KV-cache acceleration,
optional PR #380 CPU-RAM N-gram Hint Corpus, and live tok/s + VRAM telemetry.

Usage (WSL GPU):
  python3 /mnt/d/Antigravity/ColabWork/sollertia/sollertia_web.py \
    --ckpt /mnt/d/Antigravity/ColabWork/sollertia/runs/sollertia_apex_v3_620m/soup_chat_apex_v3_fp16.pt \
    --hint_index /mnt/d/Antigravity/ColabWork/sollertia/runs/sollertia_apex_v3_620m/hint_index.npz \
    --port 7860
Then open http://localhost:7860 in your browser!
"""

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from hint_corpus import NgramHintIndex
from infer_laptop import (
    GPT2_EOT_ID as GPT2_EOT,
    _query_hint_for_seq,
    _sample_next_token,
    _sync,
    load_model_safe,
)
from model import count_parameters

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Project Sollertia — Local Laptop LLM</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --user-bg: #1f2937; --bot-bg: #131922;
    --green: #3fb950;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); display: flex; height: 100vh; overflow: hidden;
  }
  aside {
    width: 280px; background: var(--panel); border-right: 1px solid var(--border);
    padding: 18px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto;
  }
  h1 { font-size: 18px; margin: 0; color: var(--accent); letter-spacing: 0.3px; }
  .badge { font-size: 11px; color: var(--muted); line-height: 1.5; background: #0d1117; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); }
  label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; margin-bottom: 4px; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  .btn {
    background: #21262d; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; cursor: pointer; font-size: 13px;
  }
  .btn:hover { border-color: var(--accent); }
  .btn-primary { background: #1f6feb; border-color: #388bfd; font-weight: 600; }
  .btn-primary:hover { background: #388bfd; }
  main { flex: 1; display: flex; flex-direction: column; height: 100vh; }
  #chat { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 820px; padding: 12px 16px; border-radius: 12px; line-height: 1.6; white-space: pre-wrap; word-wrap: break-word; font-size: 14.5px; }
  .msg.user { align-self: flex-end; background: var(--user-bg); border: 1px solid #374151; }
  .msg.bot { align-self: flex-start; background: var(--bot-bg); border: 1px solid var(--border); }
  .meta { font-size: 11px; color: var(--muted); margin-top: 6px; }
  .meta span { color: var(--green); }
  form {
    display: flex; gap: 10px; padding: 14px 20px; background: var(--panel);
    border-top: 1px solid var(--border);
  }
  textarea {
    flex: 1; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 14px; font-size: 14px; resize: none; height: 48px;
    font-family: inherit; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
</style>
</head>
<body>
<aside>
  <h1>Project Sollertia</h1>
  <div class="badge" id="info">Loading model info...</div>
  <div>
    <label><span>Max New Tokens</span><span id="v_tok">180</span></label>
    <input type="range" id="max_tokens" min="32" max="512" step="16" value="180" oninput="v_tok.textContent=this.value">
  </div>
  <div>
    <label><span>Temperature</span><span id="v_temp">0.70</span></label>
    <input type="range" id="temperature" min="0.0" max="1.3" step="0.05" value="0.70" oninput="v_temp.textContent=Number(this.value).toFixed(2)">
  </div>
  <div>
    <label><span>Top-K</span><span id="v_topk">40</span></label>
    <input type="range" id="top_k" min="1" max="100" step="1" value="40" oninput="v_topk.textContent=this.value">
  </div>
  <div>
    <label><span>Repetition Penalty</span><span id="v_rep">1.15</span></label>
    <input type="range" id="rep_pen" min="1.0" max="1.4" step="0.01" value="1.15" oninput="v_rep.textContent=Number(this.value).toFixed(2)">
  </div>
  <label style="cursor:pointer;">
    <span><input type="checkbox" id="use_hints" checked> PR #380 CPU-RAM Hints</span>
  </label>
  <label style="cursor:pointer;">
    <span><input type="checkbox" id="multi_turn" checked> Multi-Turn Memory</span>
  </label>
  <button class="btn" onclick="clearChat()">Clear Conversation</button>
</aside>
<main>
  <div id="chat"></div>
  <form onsubmit="sendMsg(event)">
    <textarea id="inp" placeholder="Ask Sollertia anything in English... (Enter to send, Shift+Enter for newline)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMsg(event);}"></textarea>
    <button class="btn btn-primary" type="submit" id="sendBtn">Send</button>
  </form>
</main>
<script>
let history = [];
fetch('/api/info').then(r => r.json()).then(d => {
  document.getElementById('info').innerHTML =
    `<b>Model:</b> ${d.ckpt}<br><b>Device:</b> ${d.device} (${d.vram_mb} MiB)<br>` +
    `<b>Params:</b> ${d.params_m}M | <b>Ctx:</b> ${d.max_seq_len}<br>` +
    `<b>Hints:</b> ${d.has_hints ? 'Loaded in RAM' : 'Disabled'}`;
});
function addMsg(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  document.getElementById('chat').appendChild(div);
  div.scrollIntoView({ behavior: 'smooth', block: 'end' });
  return div;
}
function clearChat() { history = []; document.getElementById('chat').innerHTML = ''; }
async function sendMsg(e) {
  e.preventDefault();
  const inp = document.getElementById('inp');
  const q = inp.value.trim();
  if (!q) return;
  inp.value = '';
  document.getElementById('sendBtn').disabled = true;
  addMsg('user', q);
  const botDiv = addMsg('bot', '');
  const textSpan = document.createElement('span');
  const metaDiv = document.createElement('div');
  metaDiv.className = 'meta';
  botDiv.appendChild(textSpan);
  botDiv.appendChild(metaDiv);

  const payload = {
    message: q,
    history: document.getElementById('multi_turn').checked ? history : [],
    max_new_tokens: Number(document.getElementById('max_tokens').value),
    temperature: Number(document.getElementById('temperature').value),
    top_k: Number(document.getElementById('top_k').value),
    repetition_penalty: Number(document.getElementById('rep_pen').value),
    use_hints: document.getElementById('use_hints').checked,
  };
  let fullReply = '';
  try {
    const resp = await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n\n');
      buf = lines.pop();
      for (const block of lines) {
        if (!block.startsWith('data: ')) continue;
        const ev = JSON.parse(block.slice(6));
        if (ev.token) { fullReply += ev.token; textSpan.textContent = fullReply; }
        if (ev.stats) {
          metaDiv.innerHTML = `TTFT: <span>${ev.stats.ttft_ms}ms</span> | Speed: <span>${ev.stats.tok_s} tok/s</span> | Tokens: ${ev.stats.n_tokens}`;
        }
      }
      botDiv.scrollIntoView({ behavior: 'auto', block: 'end' });
    }
    history.push({ user: q, assistant: fullReply.trim() });
    if (history.length > 8) history = history.slice(-8);
  } catch (err) {
    textSpan.textContent = '[Error] ' + err;
  }
  document.getElementById('sendBtn').disabled = false;
  inp.focus();
}
</script>
</body>
</html>
"""


class SollertiaEngine:
    def __init__(self, ckpt_path: str, hint_path: str = "", fp32_weights: bool = False):
        import tiktoken

        self.enc = tiktoken.get_encoding("gpt2")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ckpt_name = os.path.basename(ckpt_path)
        self.model, self.ckpt = load_model_safe(ckpt_path, self.device, use_fp16_weights=(not fp32_weights))
        self.hint_index = NgramHintIndex.load(hint_path) if (hint_path and os.path.exists(hint_path)) else None
        self.params_m = round(count_parameters(self.model)["total"] / 1e6, 2)
        self.vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if self.device == "cuda" else 0.0
        self.lock = threading.Lock()

    @torch.no_grad()
    def stream_chat(self, prompt: str, max_new_tokens: int, temperature: float, top_k: int, repetition_penalty: float, use_hints: bool):
        with self.lock:
            hi = self.hint_index if use_hints else None
            prompt_ids = self.enc.encode_ordinary(prompt) or [GPT2_EOT]
            max_ctx = self.model.cfg.max_seq_len
            if len(prompt_ids) > max_ctx - 1:
                prompt_ids = prompt_ids[-(max_ctx - 1) :]

            kv_cache = {}
            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if self.device == "cuda" else torch.no_grad()

            _sync(self.device)
            t0 = time.perf_counter()
            x_pre = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            ht_pre = _query_hint_for_seq(prompt_ids, hi, self.device, last_only=False)
            with amp_ctx:
                out = self.model(x_pre, hint_tuple=ht_pre, kv_cache=kv_cache, last_only=True, return_diagnostics=False)
            _sync(self.device)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            generated = []
            seq = list(prompt_ids)
            next_id = _sample_next_token(out["logits"], generated, temperature, top_k, repetition_penalty)
            t_dec0 = time.perf_counter()

            for step_i in range(max_new_tokens):
                if next_id == GPT2_EOT:
                    break
                generated.append(next_id)
                seq.append(next_id)
                yield {"token": self.enc.decode([next_id])}
                if step_i == max_new_tokens - 1 or len(seq) >= max_ctx:
                    break
                x_step = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                ht_step = _query_hint_for_seq(seq, hi, self.device, last_only=True)
                with amp_ctx:
                    out = self.model(x_step, hint_tuple=ht_step, kv_cache=kv_cache, last_only=True, return_diagnostics=False)
                next_id = _sample_next_token(out["logits"], generated, temperature, top_k, repetition_penalty)

            _sync(self.device)
            dt = max(time.perf_counter() - t_dec0, 1e-6)
            yield {
                "stats": {
                    "ttft_ms": round(ttft_ms, 1),
                    "tok_s": round(len(generated) / dt, 1),
                    "n_tokens": len(generated),
                }
            }


def make_handler(engine: SollertiaEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/info":
                body = json.dumps({
                    "ckpt": engine.ckpt_name,
                    "device": engine.device,
                    "vram_mb": engine.vram_mb,
                    "params_m": engine.params_m,
                    "max_seq_len": engine.model.cfg.max_seq_len,
                    "has_hints": engine.hint_index is not None,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/chat":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            parts = []
            for turn in req.get("history", []):
                parts.append(f"User: {turn['user']}\nAssistant: {turn['assistant']}\n")
            parts.append(f"User: {req['message']}\nAssistant:")
            prompt = "".join(parts)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for ev in engine.stream_chat(
                prompt,
                max_new_tokens=int(req.get("max_new_tokens", 180)),
                temperature=float(req.get("temperature", 0.7)),
                top_k=int(req.get("top_k", 40)),
                repetition_penalty=float(req.get("repetition_penalty", 1.15)),
                use_hints=bool(req.get("use_hints", True)),
            ):
                chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

    return Handler


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_ckpt = os.path.join(base_dir, "runs", "sollertia_apex_v5_20l", "soup_chat_apex_v5_20l_fp16.pt")
    parser = argparse.ArgumentParser(description="Sollertia Local Chat Web UI")
    parser.add_argument("--ckpt", type=str, default=default_ckpt)
    parser.add_argument("--hint_index", type=str, default="")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--fp32_weights", action="store_true")
    args = parser.parse_args()

    engine = SollertiaEngine(args.ckpt, args.hint_index, fp32_weights=args.fp32_weights)
    print(f"[Sollertia Web UI] Ready on http://{args.host}:{args.port} | {engine.ckpt_name} on {engine.device} ({engine.vram_mb} MiB)")
    ThreadingHTTPServer((args.host, args.port), make_handler(engine)).serve_forever()


if __name__ == "__main__":
    main()
