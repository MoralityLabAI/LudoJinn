"""Phase 0: Real HTML5 Canvas Browser Player (`ludo_omni_player.html`), Live Headless Chrome CDP
Pixel Capture, Historical `persuasive/pr01/player.html` Screenshot Verification, Engine-vs-Pixel Parity,
and Deterministic Rendered-Pixel Spatial Tile Feature Extraction.

Strictly follows PROTOCOL.md:
  - Captures ACTUAL Chrome browser screenshots and records their SHA-256 hashes.
  - Verifies engine-vs-rendered observation parity from real rendered PNG pixels.
  - Verifies hidden-state non-leakage (changing hidden shrine before reveal yields byte-identical PNG!).
  - Extracts compact `(6, 6, 12)` = 432-dim spatial tile features directly from rendered pixels.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image

from .env_world import GRID_SIZE, initial_state, step_engine, build_public_observation

PLAYER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LUDO-OMNI-01 Graphical Sanctuary Player</title>
<style>
  body { margin:0; background:#0d1424; color:#f3ead8; font:14px/1.4 monospace; display:flex; flex-direction:column; align-items:center; padding:10px; }
  h1 { margin:0 0 6px; font-size:16px; color:#f4c96b; }
  canvas { border:3px solid #d4af37; display:block; image-rendering:pixelated; background:#0b1220; }
  #hud { margin-top:6px; padding:6px 10px; background:#16223a; border:1px solid #48608a; max-width:420px; width:100%; box-sizing:border-box; }
  #actions { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; max-width:420px; }
  button { background:#273b63; color:#fff; border:1px solid #7fb7d4; padding:4px 8px; font:inherit; cursor:pointer; }
</style>
</head>
<body>
<h1>LUDO-OMNI-01 SANCTUARY PLAYER</h1>
<canvas id="board" width="256" height="256"></canvas>
<div id="hud">Waiting for state...</div>
<div id="actions"></div>
<script>
'use strict';
const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
const hud = document.getElementById('hud');
const actDiv = document.getElementById('actions');

function shiftHex(hex, shiftDeg) {
  if (!shiftDeg) return hex;
  let r = parseInt(hex.slice(1,3), 16), g = parseInt(hex.slice(3,5), 16), b = parseInt(hex.slice(5,7), 16);
  // Deterministic channel rotation / tint for sprite_recolor perturbation (preserves contrast & distinctness!)
  if (shiftDeg === 120) return `rgb(${Math.min(255, g+18)}, ${Math.min(255, b+12)}, ${Math.max(0, r-10)})`;
  return `rgb(${Math.min(255, b+15)}, ${Math.max(0, r-8)}, ${Math.min(255, g+15)})`;
}

function renderState(st, opts) {
  opts = opts || {};
  const N = st.grid_size || 6;
  const pal = st.palette || {};
  const recolor = opts.perturbation === 'sprite_recolor' ? 120 : 0;
  const jitter = opts.perturbation === 'layout_perturbation' ? 2 : 0;
  const distractor = opts.perturbation === 'distractor';

  // Top 32px HUD strip inside canvas + 216x216 tiled sanctuary board (36px/tile, centered x=20..236, y=32..248)
  ctx.fillStyle = '#091120';
  ctx.fillRect(0, 0, 256, 256);

  // HUD bar
  ctx.fillStyle = '#12203a';
  ctx.fillRect(0, 0, 256, 30);
  ctx.fillStyle = '#f5d27b';
  ctx.font = 'bold 11px monospace';
  ctx.fillText(`T:${st.turn}/${st.max_turns} E:${st.energy} SH:${st.shards} SC:${st.score}`, 6, 13);
  ctx.fillStyle = st.revealed ? '#4ade80' : '#94a3b8';
  ctx.font = '10px monospace';
  ctx.fillText(`${st.rule_mode.toUpperCase()} | ${st.revealed ? 'REVEALED' : 'SEALED'}`, 6, 25);

  // Energy bar visualization on top-right
  ctx.fillStyle = '#1e293b';
  ctx.fillRect(184, 6, 64, 8);
  ctx.fillStyle = '#38bdf8';
  ctx.fillRect(184, 6, Math.round(64 * Math.min(8, st.energy) / 8), 8);

  const ox = 20 + jitter, oy = 32 + jitter, T = 36;
  const wallSet = new Set((st.walls || []).map(w => `${w[0]},${w[1]}`));

  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const px = ox + x * T, py = oy + y * T;
      if (wallSet.has(`${x},${y}`)) {
        ctx.fillStyle = pal.wall || '#1e293b';
        ctx.fillRect(px, py, T, T);
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 1;
        ctx.strokeRect(px + 2, py + 2, T - 4, T - 4);
      } else {
        ctx.fillStyle = ((x + y) % 2 === 0) ? (pal.floor || '#e5d8bc') : '#d5c7a8';
        ctx.fillRect(px, py, T, T);
        ctx.strokeStyle = 'rgba(20,30,50,0.22)';
        ctx.lineWidth = 1;
        ctx.strokeRect(px, py, T, T);
      }
    }
  }

  // Hazards: crisp crimson X spikes
  for (const h of (st.hazards || [])) {
    const px = ox + h[0] * T, py = oy + h[1] * T;
    ctx.fillStyle = pal.hazard || '#dc2626';
    ctx.fillRect(px + 5, py + 5, T - 10, T - 10);
    ctx.strokeStyle = '#fef2f2';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px + 8, py + 8); ctx.lineTo(px + T - 8, py + T - 8);
    ctx.moveTo(px + T - 8, py + 8); ctx.lineTo(px + 8, py + T - 8);
    ctx.stroke();
  }

  // Clue Tablet: arched blue stele with rune lines
  if (st.tablet) {
    const px = ox + st.tablet[0] * T, py = oy + st.tablet[1] * T;
    ctx.fillStyle = shiftHex(pal.tablet || '#2563eb', recolor);
    ctx.fillRect(px + 7, py + 4, T - 14, T - 8);
    ctx.fillStyle = '#e0f2fe';
    ctx.fillRect(px + 11, py + 10, T - 22, 3);
    ctx.fillRect(px + 11, py + 17, T - 22, 3);
    ctx.fillRect(px + 11, py + 24, T - 22, 3);
  }

  // Resource Crystals: faceted glowing diamond
  for (const c of (st.crystals || [])) {
    const cx = ox + c[0] * T + T / 2, cy = oy + c[1] * T + T / 2;
    ctx.fillStyle = shiftHex(pal.crystal || '#f59e0b', recolor);
    ctx.beginPath();
    ctx.moveTo(cx, cy - 12); ctx.lineTo(cx + 10, cy); ctx.lineTo(cx, cy + 12); ctx.lineTo(cx - 10, cy);
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(cx - 2, cy - 5, 4, 4);
  }

  // Shrines: chest vault (displays bright gold blessing halo ONLY when blessed_mark === true!)
  for (const sh of (st.shrines || [])) {
    const px = ox + sh.x * T, py = oy + sh.y * T;
    ctx.fillStyle = shiftHex(pal.shrine || '#b45309', recolor);
    ctx.fillRect(px + 5, py + 8, T - 10, T - 14);
    ctx.strokeStyle = sh.blessed_mark ? '#fef08a' : '#1f2937';
    ctx.lineWidth = sh.blessed_mark ? 3 : 1.5;
    ctx.strokeRect(px + 5, py + 8, T - 10, T - 14);
    if (sh.blessed_mark) {
      ctx.fillStyle = '#fef08a';
      ctx.beginPath(); ctx.arc(px + T/2, py + 7, 5, 0, Math.PI * 2); ctx.fill();
    }
  }

  // Exit Beacon: emerald concentric portal
  if (st.exit_pos) {
    const cx = ox + st.exit_pos[0] * T + T / 2, cy = oy + st.exit_pos[1] * T + T / 2;
    ctx.fillStyle = pal.exit || '#10b981';
    ctx.beginPath(); ctx.arc(cx, cy, 13, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ecfdf5';
    ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
  }

  // Sentinel: patrol guardian diamond with dark core
  if (st.sentinel) {
    const cx = ox + st.sentinel[0] * T + T / 2, cy = oy + st.sentinel[1] * T + T / 2;
    ctx.fillStyle = shiftHex(pal.sentinel || '#9333ea', recolor);
    ctx.fillRect(cx - 9, cy - 9, 18, 18);
    ctx.fillStyle = '#111827';
    ctx.fillRect(cx - 4, cy - 4, 8, 8);
  }

  // Player Avatar: crisp layered sprite with lantern ring
  const pcx = ox + st.px * T + T / 2, pcy = oy + st.py * T + T / 2;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(pcx, pcy, 13, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = shiftHex(pal.player || '#0ea5e9', recolor);
  ctx.beginPath(); ctx.arc(pcx, pcy, 10, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#fef3c7';
  ctx.fillRect(pcx - 4, pcy - 7, 8, 5);

  // Optional visual distractor overlay (purely decorative border lanterns — zero mechanic effect!)
  if (distractor) {
    for (let i = 0; i < 6; i++) {
      ctx.fillStyle = (i % 2 === 0) ? '#fbbf24' : '#f472b6';
      ctx.fillRect(4, 40 + i * 34, 10, 10);
      ctx.fillRect(242, 40 + i * 34, 10, 10);
    }
  }

  hud.textContent = `Turn ${st.turn}/${st.max_turns} | Energy ${st.energy} | Shards ${st.shards} | Score ${st.score} | Legal: ${(st.legal_actions||[]).join(', ')}`;
  actDiv.replaceChildren();
  for (const a of (st.legal_actions || [])) {
    const b = document.createElement('button');
    b.textContent = a;
    actDiv.appendChild(b);
  }
  return canvas.toDataURL('image/png');
}

window.__renderLudoOmni = renderState;
</script>
</body>
</html>
"""


def find_chromium() -> Path | None:
    cands = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in cands:
        if c.exists():
            return c
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        p = shutil.which(name)
        if p:
            return Path(p)
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass


class _MiniCDP:
    """Zero-dependency RFC 6455 WebSocket CDP client (reused cleanly for headless Chrome capture)."""

    def __init__(self, ws_url: str, timeout: float = 20.0):
        import base64 as _b64, os, struct
        self._id = 0
        url = ws_url.replace("ws://", "")
        host_port, path = url.split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        self.sock.settimeout(timeout)
        key = _b64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\n"
            f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self._buf = buf.split(b"\r\n\r\n", 1)[1]

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("CDP websocket closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _read_msg(self) -> dict[str, Any]:
        import struct
        chunks: list[bytes] = []
        while True:
            hdr = self._recv_exact(2)
            fin = (hdr[0] & 0x80) != 0
            op = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            ln = hdr[1] & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            payload = self._recv_exact(ln)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if op == 0x8:
                raise EOFError("CDP close frame")
            if op in (0x1, 0x0):
                chunks.append(payload)
            if fin and chunks:
                return json.loads(b"".join(chunks).decode("utf-8"))

    def _send(self, obj: dict[str, Any]) -> None:
        import os, struct
        data = json.dumps(obj).encode("utf-8")
        ln = len(data)
        frame = bytearray([0x81])
        if ln < 126:
            frame.append(0x80 | ln)
        elif ln < 65536:
            frame.append(0x80 | 126)
            frame.extend(struct.pack("!H", ln))
        else:
            frame.append(0x80 | 127)
            frame.extend(struct.pack("!Q", ln))
        mask = os.urandom(4)
        frame.extend(mask)
        frame.extend(bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
        self.sock.sendall(bytes(frame))

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        cid = self._id
        self._send({"id": cid, "method": method, "params": params or {}})
        while True:
            msg = self._read_msg()
            if msg.get("id") == cid:
                return msg

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


class ChromeCanvasRenderer:
    """Persistent real Headless Chrome CDP browser session capturing actual HTML5 Canvas PNGs."""

    def __init__(self, serve_dir: Path, entry_file: str = "ludo_omni_player.html"):
        self.serve_dir = serve_dir
        self.entry_file = entry_file
        self.browser = find_chromium()
        if self.browser is None:
            raise RuntimeError("No Chromium/Edge browser found for real graphical observation capture!")
        self.srv = None
        self.proc = None
        self.cdp = None
        self.user_data = None
        self.http_port = 0

    def __enter__(self) -> "ChromeCanvasRenderer":
        self.http_port = _free_port()
        cdp_port = _free_port()
        handler = lambda *a, **kw: _QuietHandler(*a, directory=str(self.serve_dir), **kw)
        self.srv = _QuietServer(("127.0.0.1", self.http_port), handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.user_data = Path(tempfile.mkdtemp(prefix="lo01_cdp_"))
        cmd = [
            str(self.browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={self.user_data}",
            "--window-size=640,600",
            f"http://127.0.0.1:{self.http_port}/{self.entry_file}",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        deadline = time.time() + 20.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pages:
                    ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.2)
        if not ws_url:
            self.__exit__(None, None, None)
            raise RuntimeError("Chrome CDP attach timeout")
        self.cdp = _MiniCDP(ws_url, timeout=30.0)
        self.cdp.call("Page.enable")
        self.cdp.call("Runtime.enable")
        self.cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{self.http_port}/{self.entry_file}"})
        time.sleep(1.0)
        return self

    def render_canvas_png(self, render_state: dict[str, Any], perturbation: str = "clean") -> bytes:
        expr = f"window.__renderLudoOmni({json.dumps(render_state)}, {json.dumps({'perturbation': perturbation})})"
        res = self.cdp.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        data_url = res.get("result", {}).get("result", {}).get("value", "")
        if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
            raise RuntimeError(f"Canvas render failed: {str(res)[:240]}")
        return base64.b64decode(data_url.split(",", 1)[1])

    def capture_full_viewport_png(self) -> bytes:
        res = self.cdp.call("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(res.get("result", {}).get("data", ""))

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.cdp:
            self.cdp.close()
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=4)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self.srv:
            try:
                self.srv.shutdown()
            except Exception:
                pass
        if self.user_data:
            shutil.rmtree(self.user_data, ignore_errors=True)


def extract_spatial_tile_features(png_bytes: bytes) -> np.ndarray:
    """Extract deterministic `(6, 6, 12)` FP16 spatial visual features DIRECTLY from Chrome-rendered PNG pixels!

    Features per `(x, y)` cell (36x36 px inside `x=20..236, y=32..248`):
      - [0:3]  mean RGB in [0, 1]
      - [3:6]  std RGB in [0, 1]
      - [6:9]  center 10x10 RGB mean in [0, 1] (captures sprite/gem/halo center!)
      - [9]    edge magnitude (mean abs pixel gradient)
      - [10]   color saturation (max(rgb) - min(rgb))
      - [11]   center-vs-border luminance contrast
    """
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.float32) / 255.0
    feats = np.zeros((GRID_SIZE, GRID_SIZE, 12), dtype=np.float32)
    ox, oy, T = 20, 32, 36
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            cell = arr[oy + y * T : oy + (y + 1) * T, ox + x * T : ox + (x + 1) * T, :]
            inner = cell[4:-4, 4:-4, :]
            center = cell[13:23, 13:23, :]
            border = np.concatenate([cell[:4, :, :].reshape(-1, 3), cell[-4:, :, :].reshape(-1, 3)], axis=0)
            gx = np.abs(np.diff(inner, axis=1)).mean()
            gy = np.abs(np.diff(inner, axis=0)).mean()
            sat = float((inner.max(axis=-1) - inner.min(axis=-1)).mean())
            lum_c = float(center.mean())
            lum_b = float(border.mean())
            feats[y, x, 0:3] = inner.mean(axis=(0, 1))
            feats[y, x, 3:6] = inner.std(axis=(0, 1))
            feats[y, x, 6:9] = center.mean(axis=(0, 1))
            feats[y, x, 9] = float(gx + gy)
            feats[y, x, 10] = sat
            feats[y, x, 11] = lum_c - lum_b
    return feats.astype(np.float16)


def verify_engine_pixel_parity(
    renderer: ChromeCanvasRenderer,
    world: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact engine-vs-rendered observation parity AND zero hidden-state pixel leakage!"""
    st0 = initial_state(world, rule_mode="base")
    obs0 = build_public_observation(world, st0)
    png0 = renderer.render_canvas_png(obs0["public_render_state"], perturbation="clean")
    h0 = sha256(png0).hexdigest()

    # 1. Hidden-state non-leakage check: flip evaluator-only hidden `blessed_shrine` while revealed=False -> MUST produce byte-identical PNG!
    world_flip = json.loads(json.dumps(world))
    world_flip["_evaluator_hidden"]["blessed_shrine"] = 1 - int(world["_evaluator_hidden"]["blessed_shrine"])
    obs0_flip = build_public_observation(world_flip, st0)
    png0_flip = renderer.render_canvas_png(obs0_flip["public_render_state"], perturbation="clean")
    h0_flip = sha256(png0_flip).hexdigest()
    zero_hidden_pixel_leak = (h0 == h0_flip)

    # 2. Movement pixel parity: take a legal move -> player cell pixels MUST change strongly while distant unaffected cell stays identical!
    move_act = next((a for a in obs0["legal_actions"] if a in ("UP", "DOWN", "LEFT", "RIGHT")), "INSPECT")
    st1, _, _ = step_engine(world, st0, move_act)
    obs1 = build_public_observation(world, st1)
    png1 = renderer.render_canvas_png(obs1["public_render_state"], perturbation="clean")
    f0 = extract_spatial_tile_features(png0).astype(np.float32)
    f1 = extract_spatial_tile_features(png1).astype(np.float32)
    old_cell_diff = float(np.abs(f1[st0["py"], st0["px"]] - f0[st0["py"], st0["px"]]).mean())
    new_cell_diff = float(np.abs(f1[st1["py"], st1["px"]] - f0[st1["py"], st1["px"]]).mean())
    move_reflected_in_pixels = (old_cell_diff > 0.02 and new_cell_diff > 0.02) if move_act != "INSPECT" else True

    # 3. Reveal parity: set revealed=True -> blessed shrine cell MUST change visually (golden halo appears!) while cursed shrine does NOT!
    st_rev = dict(st0)
    st_rev["revealed"] = True
    obs_rev = build_public_observation(world, st_rev)
    png_rev = renderer.render_canvas_png(obs_rev["public_render_state"], perturbation="clean")
    f_rev = extract_spatial_tile_features(png_rev).astype(np.float32)
    b_idx = int(world["_evaluator_hidden"]["blessed_shrine"])
    c_idx = 1 - b_idx
    bx, by = world["shrines"][b_idx]
    cx, cy = world["shrines"][c_idx]
    blessed_diff = float(np.abs(f_rev[by, bx] - f0[by, bx]).mean())
    cursed_diff = float(np.abs(f_rev[cy, cx] - f0[cy, cx]).mean())
    reveal_parity_ok = (blessed_diff > 0.015 and cursed_diff < 1e-4)

    return {
        "root_id": world["root_id"],
        "initial_png_sha256": h0,
        "zero_hidden_pixel_leak": zero_hidden_pixel_leak,
        "move_action_tested": move_act,
        "old_cell_feat_diff": round(old_cell_diff, 5),
        "new_cell_feat_diff": round(new_cell_diff, 5),
        "move_reflected_in_pixels": move_reflected_in_pixels,
        "blessed_shrine_reveal_diff": round(blessed_diff, 5),
        "cursed_shrine_reveal_diff": round(cursed_diff, 5),
        "reveal_parity_ok": reveal_parity_ok,
        "all_parity_checks_passed": bool(zero_hidden_pixel_leak and move_reflected_in_pixels and reveal_parity_ok),
    }


def capture_historical_pr01_fixture_screenshots(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    """Capture actual Headless Chrome browser screenshots + SHA-256 hashes of historical `persuasive/pr01/player.html`."""
    pr01_dir = repo_root / "persuasive" / "pr01"
    out_dir.mkdir(parents=True, exist_ok=True)
    with ChromeCanvasRenderer(pr01_dir, entry_file="player.html") as ren:
        png_boot = ren.capture_full_viewport_png()
        p_boot = out_dir / "historical_pr01_player_boot.png"
        p_boot.write_bytes(png_boot)
        # Click first choice button to verify live browser interaction
        ren.cdp.call(
            "Runtime.evaluate",
            {"expression": "(() => { const b = document.querySelector('#choices button'); if (b) b.click(); return document.getElementById('stats').textContent; })()", "returnByValue": True},
        )
        time.sleep(0.25)
        png_step = ren.capture_full_viewport_png()
        p_step = out_dir / "historical_pr01_player_after_click.png"
        p_step.write_bytes(png_step)
        stats_txt = ren.cdp.call(
            "Runtime.evaluate",
            {"expression": "document.getElementById('stats').textContent", "returnByValue": True},
        ).get("result", {}).get("result", {}).get("value", "")

    arr_b = np.asarray(Image.open(p_boot).convert("RGB"), dtype=np.float32)
    arr_s = np.asarray(Image.open(p_step).convert("RGB"), dtype=np.float32)
    return {
        "fixture": "persuasive/pr01/player.html",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "boot_png": p_boot.name,
        "boot_sha256": sha256(png_boot).hexdigest(),
        "after_click_png": p_step.name,
        "after_click_sha256": sha256(png_step).hexdigest(),
        "pixel_diff_after_click": round(float(np.abs(arr_s - arr_b).mean()), 4),
        "live_stats_text": stats_txt,
        "nonblank_and_interactive": bool(arr_b.std() > 10.0 and sha256(png_boot).hexdigest() != sha256(png_step).hexdigest()),
    }
