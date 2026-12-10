"""Live Inductive Benchmark Dashboard (http://127.0.0.1:18795).

Real-time comparison across:
  - Inkling-2-Mini on RTX 5080 GPU + Pocket Goblin (Goose GDK)
  - Bonsai 2.5 27B MTP on AMD XDNA2 NPU (RAM, 0 MiB VRAM) + Goose CLI
  - Prior sequential Bonsai + XDNA2 + InkyMini baseline

Includes live Chrome CDP screenshots, trace log stats & downloads (`/traces/<arm>/<file>`),
and direct clickable playtest links (`/play/<arm>/index.html`).
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import subprocess
from urllib.parse import unquote

BENCH_ROOT = Path(r"<QANDIL_BENCH_ROOT>")
RUNS_DIR = BENCH_ROOT / "runs"


def gpu_line() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,enforced.power.limit,pstate,temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=4,
        ).strip()
    except Exception:
        return "unavailable"


def latest_screenshot_dir(arm_dir: Path) -> Path | None:
    ss_root = arm_dir / "screenshots"
    if not ss_root.exists():
        return None
    step_dirs = sorted([p for p in ss_root.iterdir() if p.is_dir() and (p / "chrome_boot.png").exists()])
    return step_dirs[-1] if step_dirs else None


def trace_summary_html(arm_dir: Path) -> str:
    tdir = arm_dir / "traces"
    if not tdir.exists():
        return "<em>—</em>"
    links = []
    for p in sorted(tdir.iterdir()):
        if not p.is_file():
            continue
        sz = p.stat().st_size
        kb = f"{sz/1024:.1f}KB" if sz >= 1024 else f"{sz}B"
        if p.suffix == ".jsonl":
            try:
                lines = sum(1 for _ in p.open("rb"))
            except Exception:
                lines = 0
            label = f"{p.name} ({lines}L)"
        else:
            label = f"{p.name} ({kb})"
        links.append(f'<a href="/traces/{arm_dir.name}/{p.name}" target="_blank">{label}</a>')
    return " · ".join(links[:6]) or "<em>initializing...</em>"


def render_html() -> str:
    st = json.loads((BENCH_ROOT / "live_status.json").read_text(encoding="utf-8")) if (BENCH_ROOT / "live_status.json").exists() else {}
    rows = ""
    gallery = ""
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir()):
            if not d.is_dir():
                continue
            lp = d / "arm_ledger.json"
            data = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {"mode": "initializing...", "steps": [], "latest_eval": {}}
            ev = data.get("latest_eval", {})
            ts = ev.get("tracks", {})
            steps = data.get("steps", [])
            has_idx = (d / "workspace" / "index.html").exists()
            play_link = f'<a href="/play/{d.name}/index.html" target="_blank"><b>▶ Play Live</b></a>' if has_idx else "<em>building...</em>"
            rows += (
                f"<tr><td><b>{d.name}</b></td><td>{data.get('mode')}</td><td>{len(steps)}</td>"
                f"<td><b>{ev.get('core_benchmark_100',0)}/100</b></td><td>+{ev.get('richness_bonus',0)}</td>"
                f"<td>{ts.get('A_chrome_runtime_30',{}).get('score',0)}/30</td>"
                f"<td>{ts.get('B_ludojinn_contracts_36',{}).get('score',0)}/36</td>"
                f"<td>{ts.get('C_crystalis_zelda_world_24',{}).get('score',0)}/24</td>"
                f"<td>{ts.get('D_thematic_cohesion_10',{}).get('score',0)}/10</td>"
                f"<td>{play_link}</td><td class='traces'>{trace_summary_html(d)}</td></tr>"
            )
            lss = latest_screenshot_dir(d)
            if lss is not None:
                step_tag = lss.name
                gallery += (
                    f'<div class="card"><h3>{d.name} — Headless Chrome Capture ({step_tag}) · {play_link}</h3>'
                    f'<div class="shots">'
                    f'<figure><img src="/shots/{d.name}/{step_tag}/chrome_boot.png"><figcaption>Boot</figcaption></figure>'
                    f'<figure><img src="/shots/{d.name}/{step_tag}/chrome_after_move.png"><figcaption>After WASD/Arrow Move</figcaption></figure>'
                    f'<figure><img src="/shots/{d.name}/{step_tag}/chrome_after_action.png"><figcaption>After Space Charge + E/1-4</figcaption></figure>'
                    f'</div></div>'
                )
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><meta http-equiv='refresh' content='12'>
<title>Qandil Inductive Benchmark — Dual GPU+NPU Goose & Pocket Goblin</title>
<style>
body{{background:#091222;color:#f5ebd6;font-family:Segoe UI,sans-serif;padding:20px;max-width:1420px;margin:auto;}}
h1{{color:#e6b85c;margin-bottom:6px;}} h3{{color:#2eb8a6;margin:0 0 10px 0;}}
a{{color:#49d1bc;text-decoration:none;}} a:hover{{text-decoration:underline;}}
.card{{background:#10203a;border:1px solid #e6b85c55;border-radius:10px;padding:14px;margin:12px 0;}}
table{{width:100%;border-collapse:collapse;font-size:0.83rem;}} th,td{{padding:7px;border-bottom:1px solid #ffffff1a;text-align:left;vertical-align:top;}}
th{{color:#2eb8a6;}} .traces{{font-size:0.75rem;max-width:320px;word-break:break-word;}}
.shots{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;}}
figure{{margin:0;text-align:center;font-size:0.8rem;color:#c9d6e8;}} img{{width:100%;border-radius:6px;border:1px solid #e6b85c44;}}
</style></head><body>
<h1>Inductive Crystalis-Zelda-Islamic Game-Dev Benchmark (Goose + Pocket Goblin)</h1>
<p><b>RTX 5080 GPU:</b> Local Inkling-2-Mini (18097) + Pocket Goblin GDK &nbsp;|&nbsp; <b>AMD XDNA2 NPU (RAM):</b> Local Bonsai 2.5 27B MTP (52625) + Goose CLI &nbsp;|&nbsp; Paid API spend: <b>$0.00</b></p>
<div class="card"><b>Active Workers:</b> <code>{json.dumps(st)}</code><br><b>RTX 5080 Telemetry:</b> <code>{gpu_line()}</code></div>
<div class="card"><table><tr><th>Workspace Arm</th><th>Runtime / Silicon</th><th>Checks</th><th>Core /100</th><th>Rich</th><th>Chrome /30</th><th>LudoJinn /36</th><th>World /24</th><th>Theme /10</th><th>Playtest</th><th>Agent Trace Logs</th></tr>
{rows or '<tr><td colspan="11">Starting workers...</td></tr>'}</table></div>
{gallery}
</body></html>"""


class H(BaseHTTPRequestHandler):
    def _send_file(self, root: Path, rel: str, force_text: bool = False):
        rel = unquote(rel).lstrip("/\\")
        if ".." in rel:
            self.send_error(403)
            return
        target = (root / rel).resolve()
        if not str(target).startswith(str(root.resolve())) or not target.is_file():
            self.send_error(404)
            return
        ctype = "text/plain; charset=utf-8" if force_text else (mimetypes.guess_type(str(target))[0] or "application/octet-stream")
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            b = render_html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if path.startswith("/play/"):
            parts = path[len("/play/"):].split("/", 1)
            if len(parts) == 2:
                self._send_file(RUNS_DIR / parts[0] / "workspace", parts[1] or "index.html")
                return
        if path.startswith("/shots/"):
            parts = path[len("/shots/"):].split("/", 1)
            if len(parts) == 2:
                self._send_file(RUNS_DIR / parts[0] / "screenshots", parts[1])
                return
        if path.startswith("/traces/"):
            parts = path[len("/traces/"):].split("/", 1)
            if len(parts) == 2:
                self._send_file(RUNS_DIR / parts[0] / "traces", parts[1], force_text=True)
                return
        self.send_error(404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("[Inductive Bench Dashboard] Live at http://127.0.0.1:18795", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 18795), H).serve_forever()
