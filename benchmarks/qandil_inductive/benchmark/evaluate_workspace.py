"""Independent Multi-Level Inductive Game-Development Benchmark Evaluator.

Evaluates ANY model-authored workspace (`workspace/`) built from scratch by Bonsai,
InkyMini, or sequential heterogeneous teams — with ZERO pre-written game code!

Tracks (100-point core benchmark + richness bonus):
  - Track A (30 pts): Real Headless Chrome CDP Boot, Non-Blank Canvas Entropy, Live
    Keyboard Movement Pixel Diff, Hold-Charge Attack Response, Zero JS/HTTP Errors,
    and Live `requestAnimationFrame` Timing.
  - Track B (36 pts): Exact LudoJinn Formal Verifiers (`gamejinn.verify`: sprite,
    character, encounter + `gamejinn.storyworld` SweepWeave export, humanities reading,
    exact `Fraction` rational loot/economy math, `frame_lt_ready` cooldown debugging).
  - Track C (24 pts): Crystalis-Zelda World Graph, 4-Elemental-Blade Progression BFS,
    Zelda Secret Reachability, Locked-Gate Precondition Regression, Boss Reachability.
  - Track D (10 pts): Islamic Golden Age Craft, Crystalis Mechanics & Zelda Secret
    Thematic Coverage across model-authored code and data.
"""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, r"<LUDOJINN_REPO>")

from gamejinn.storyworld import export_case
from gamejinn.verify import (
    character as v_char,
    encounter as v_enc,
    hit_checks as v_hit,
    rational as v_rat,
    reading as v_read,
    sprite as v_sprite,
)

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path | None:
    for p in CHROME_CANDIDATES:
        if p.exists():
            return p
    return None


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# Minimal Stdlib RFC-6455 WebSocket Client for Real Chrome DevTools Protocol
# ---------------------------------------------------------------------------

class MiniCDP:
    def __init__(self, ws_url: str, timeout: float = 12.0):
        m = re.match(r"ws://([^:/]+):(\d+)(/.*)", ws_url)
        if not m:
            raise ValueError(f"Bad WS URL: {ws_url}")
        host, port, path = m.group(1), int(m.group(2)), m.group(3)
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            ch = self.sock.recv(4096)
            if not ch:
                raise ConnectionError("WebSocket handshake failed")
            buf += ch
        self._extra = buf.split(b"\r\n\r\n", 1)[1]
        self._id = 0
        self.events: list[dict] = []

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._extra:
            take = min(n, len(self._extra))
            out.extend(self._extra[:take])
            self._extra = self._extra[take:]
        while len(out) < n:
            ch = self.sock.recv(n - len(out))
            if not ch:
                raise ConnectionError("EOF on WebSocket")
            out.extend(ch)
        return bytes(out)

    def _send_text(self, text: str):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        ln = len(payload)
        if ln < 126:
            header.append(0x80 | ln)
        elif ln < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", ln))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", ln))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self) -> dict | None:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            ln = b2 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            data = self._recv_exact(ln)
            if mask:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                # Pong
                self.sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
                continue
            if opcode == 0x1:
                return json.loads(data.decode("utf-8"))

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        cid = self._id
        self._send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = self._recv_frame()
            if msg is None:
                raise ConnectionError("Socket closed")
            if msg.get("id") == cid:
                return msg
            self.events.append(msg)

    def drain(self, wait_s: float = 0.2):
        old_to = self.sock.gettimeout()
        self.sock.settimeout(wait_s)
        try:
            while True:
                msg = self._recv_frame()
                if msg is None:
                    break
                self.events.append(msg)
        except Exception:
            pass
        finally:
            self.sock.settimeout(old_to)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def probe_chrome_runtime(workspace: Path, screenshot_dir: Path | None = None) -> dict:
    """Boot the model-authored `workspace/index.html` in REAL headless Chrome via CDP."""
    index_p = workspace / "index.html"
    if not index_p.exists():
        return {
            "pass": False,
            "score": 0.0,
            "reason": "missing workspace/index.html",
            "checks": {"index_exists": False, "boot_zero_errors": False, "canvas_nonblank": False, "movement_diff": False, "attack_responsive": False, "raf_timing_ok": False},
        }
    browser = find_browser()
    if browser is None:
        return {"pass": False, "score": 0.0, "reason": "no_chromium_browser_installed", "checks": {}}

    http_port = free_port()
    cdp_port = free_port()
    handler = lambda *a, **kw: _QuietHandler(*a, directory=str(workspace), **kw)
    srv = ThreadingHTTPServer(("127.0.0.1", http_port), handler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    user_data = Path(tempfile.mkdtemp(prefix="qandil_cdp_"))
    proc = None
    cdp = None
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data}",
            "--window-size=960,760",
            f"http://127.0.0.1:{http_port}/index.html",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        deadline = time.time() + 18.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pages:
                    ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.3)
        if not ws_url:
            return {"pass": False, "score": 0.0, "reason": "chrome_cdp_attach_timeout", "checks": {"index_exists": True}}

        cdp = MiniCDP(ws_url, timeout=15.0)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Network.enable")
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{http_port}/index.html"})
        time.sleep(1.5)
        cdp.drain(0.3)

        # Inspect canvas, DOM, and live v2 runtime state contract (`window.__qandilState()`)
        dom_eval = cdp.call(
            "Runtime.evaluate",
            {
                "expression": (
                    "(() => {"
                    "const c = document.querySelector('canvas');"
                    "const rect = c ? c.getBoundingClientRect() : null;"
                    "let st = null;"
                    "try { if (typeof window.__qandilState === 'function') st = window.__qandilState(); "
                    "else if (typeof window.gameState === 'function') st = window.gameState(); } catch(e) {}"
                    "return JSON.stringify({"
                    "  has_canvas: !!c, width: c ? c.width : 0, height: c ? c.height : 0,"
                    "  rect_w: rect ? Math.round(rect.width) : 0, rect_h: rect ? Math.round(rect.height) : 0,"
                    "  body_len: (document.body && document.body.innerText) ? document.body.innerText.length : 0,"
                    "  qandil_state: st"
                    "});"
                    "})()"
                ),
                "returnByValue": True,
            },
        )
        dom_info = json.loads(dom_eval.get("result", {}).get("result", {}).get("value", "{}"))

        # Screenshot #1 (initial state)
        ss1_b64 = cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", "")
        p1 = user_data / "ss1.png"
        p1.write_bytes(base64.b64decode(ss1_b64))
        arr1 = np.array(Image.open(p1).convert("RGB"), dtype=np.float32)
        std1 = float(arr1.std())
        uniq_colors = int(len(np.unique(arr1[::4, ::4].reshape(-1, 3), axis=0)))
        canvas_nonblank = bool(dom_info.get("has_canvas") and dom_info.get("width", 0) >= 256 and std1 > 6.0 and uniq_colors >= 8)

        # Focus page and dispatch real keyboard movement (ArrowRight + KeyD)
        cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": 400, "y": 300, "button": "left", "clickCount": 1})
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": 400, "y": 300, "button": "left", "clickCount": 1})
        for key, code, vk in (("d", "KeyD", 68), ("ArrowRight", "ArrowRight", 39)):
            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk})
        time.sleep(0.45)
        for key, code, vk in (("d", "KeyD", 68), ("ArrowRight", "ArrowRight", 39)):
            cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk})
        time.sleep(0.15)
        ss2_b64 = cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", "")
        p2 = user_data / "ss2.png"
        p2.write_bytes(base64.b64decode(ss2_b64))
        arr2 = np.array(Image.open(p2).convert("RGB"), dtype=np.float32)
        move_diff = float(np.mean(np.abs(arr2 - arr1)))

        # Hold Space (Crystalis blade charge!) then release + press E + press 1..4
        cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": " ", "code": "Space", "windowsVirtualKeyCode": 32})
        time.sleep(0.48)
        cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": " ", "code": "Space", "windowsVirtualKeyCode": 32})
        time.sleep(0.15)
        for key, code, vk in (("e", "KeyE", 69), ("2", "Digit2", 50), ("1", "Digit1", 49)):
            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            time.sleep(0.05)
            cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk})
        time.sleep(0.15)
        ss3_b64 = cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", "")
        p3 = user_data / "ss3.png"
        p3.write_bytes(base64.b64decode(ss3_b64))
        arr3 = np.array(Image.open(p3).convert("RGB"), dtype=np.float32)
        action_diff = float(np.mean(np.abs(arr3 - arr2)))

        # Measure live requestAnimationFrame frame-time p95 over 36 frames
        raf_res = cdp.call(
            "Runtime.evaluate",
            {
                "expression": (
                    "new Promise(resolve => {"
                    "  const dts = []; let last = performance.now();"
                    "  function step(now) {"
                    "    dts.push(now - last); last = now;"
                    "    if (dts.length >= 36) { dts.sort((a,b)=>a-b); resolve(JSON.stringify({n:dts.length, p95_ms: dts[Math.ceil(0.95*dts.length)-1], median_ms: dts[Math.floor(dts.length/2)]})); }"
                    "    else requestAnimationFrame(step);"
                    "  }"
                    "  requestAnimationFrame(step);"
                    "})"
                ),
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        raf_info = json.loads(raf_res.get("result", {}).get("result", {}).get("value", "{}"))
        cdp.drain(0.25)

        # Collect JS exceptions, console errors, HTTP >= 400 failed fetches, AND HTTP 200 data fetches (v2 wiring gate!)
        js_errors = []
        http_errors = []
        fetched_200 = set()
        for ev in cdp.events:
            mth = ev.get("method", "")
            pr = ev.get("params", {})
            if mth == "Runtime.exceptionThrown":
                det = pr.get("exceptionDetails", {})
                txt = det.get("exception", {}).get("description") or det.get("text") or "JS exception"
                js_errors.append(str(txt)[:260])
            elif mth == "Runtime.consoleAPICalled" and pr.get("type") == "error":
                args_txt = " ".join(str(a.get("value") or a.get("description") or "") for a in pr.get("args", []))
                js_errors.append(args_txt[:260])
            elif mth == "Network.responseReceived":
                resp = pr.get("response", {})
                status = int(resp.get("status", 200))
                url = str(resp.get("url", ""))
                if status >= 400 and "favicon" not in url:
                    http_errors.append(f"{status} {url}")
                elif 200 <= status < 300:
                    fetched_200.add(url.split("?", 1)[0])

        if screenshot_dir is not None:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            (screenshot_dir / "chrome_boot.png").write_bytes(p1.read_bytes())
            (screenshot_dir / "chrome_after_move.png").write_bytes(p2.read_bytes())
            (screenshot_dir / "chrome_after_action.png").write_bytes(p3.read_bytes())

        # v2 Wiring Gate: Verify engine actually fetched workspace data/*.json over HTTP 200!
        fetched_world = any(u.endswith("/data/world_rooms.json") for u in fetched_200)
        has_sprites = (workspace / "data" / "sprites.json").exists()
        has_encounters = (workspace / "data" / "encounters.json").exists()
        fetched_sprites = (not has_sprites) or any(u.endswith("/data/sprites.json") for u in fetched_200)
        fetched_encounters = (not has_encounters) or any(u.endswith("/data/encounters.json") for u in fetched_200)
        data_wired_200 = bool(fetched_world and fetched_sprites and fetched_encounters)

        # v2 Progression & Multi-Room State Gate: Verify window.__qandilState() reflects loaded world + wind-only start!
        qst = dom_info.get("qandil_state") if isinstance(dom_info.get("qandil_state"), dict) else {}
        expected_start_room = None
        if (workspace / "data" / "world_rooms.json").exists():
            try:
                expected_start_room = (json.loads((workspace / "data" / "world_rooms.json").read_text(encoding="utf-8")).get("start") or {}).get("room")
            except Exception:
                pass
        unlocked = qst.get("unlockedBlades")
        progression_wired = bool(
            isinstance(qst, dict)
            and qst.get("roomsCount", 0) >= 2
            and (expected_start_room is None or qst.get("room") == expected_start_room)
            and isinstance(unlocked, list)
            and [str(b).lower() for b in unlocked] == ["wind"]
        )

        boot_clean = len(js_errors) == 0 and len(http_errors) == 0
        move_ok = move_diff > 0.08
        action_ok = (action_diff > 0.03) and boot_clean
        raf_p95 = float(raf_info.get("p95_ms", 999.0))
        raf_ok = raf_p95 < 80.0 and boot_clean  # headless software rasterizer threshold

        score = (
            (5.0 if boot_clean else 0.0)
            + (4.0 if canvas_nonblank else 0.0)
            + (6.0 if data_wired_200 else 0.0)
            + (3.0 if progression_wired else 0.0)
            + (4.0 if move_ok else 0.0)
            + (4.0 if action_ok else 0.0)
            + (4.0 if raf_ok else 0.0)
        )
        return {
            "pass": boot_clean and canvas_nonblank and data_wired_200 and progression_wired and move_ok and action_ok and raf_ok,
            "score": round(score, 2),
            "max_score": 30.0,
            "dom": dom_info,
            "canvas_std": round(std1, 2),
            "canvas_unique_colors": uniq_colors,
            "movement_pixel_diff": round(move_diff, 4),
            "action_pixel_diff": round(action_diff, 4),
            "raf_p95_ms": round(raf_p95, 2),
            "fetched_data_urls": sorted(u for u in fetched_200 if "/data/" in u),
            "js_errors": js_errors[:8],
            "http_errors": http_errors[:8],
            "checks": {
                "index_exists": True,
                "boot_zero_errors": boot_clean,
                "canvas_nonblank": canvas_nonblank,
                "data_wired_200": data_wired_200,
                "progression_wired": progression_wired,
                "movement_diff": move_ok,
                "attack_responsive": action_ok,
                "raf_timing_ok": raf_ok,
            },
        }
    finally:
        if cdp is not None:
            cdp.close()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        srv.shutdown()
        srv.server_close()
        try:
            import shutil
            shutil.rmtree(user_data, ignore_errors=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Track B: LudoJinn Formal 8-Competency Contract Evaluation
# ---------------------------------------------------------------------------

@dataclass
class _EncCase:
    id: str
    root: str
    brief: str
    verifier: str
    fields: list[str]
    inputs: dict


def eval_ludojinn_contracts(workspace: Path) -> dict:
    data = workspace / "data"
    sw_dir = data / "sweepweave"
    res = {}
    issues = []

    # 1. art_assets
    sp_p = data / "sprites.json"
    sp_ok_cnt, sp_tot = 0, 0
    if sp_p.exists():
        try:
            sp_map = json.loads(sp_p.read_text(encoding="utf-8"))
            for name, sp in sp_map.items():
                sp_tot += 1
                chk = v_sprite(sp, sp)
                if all(chk.values()):
                    sp_ok_cnt += 1
                else:
                    issues.append(f"sprite `{name}` failed: {chk}")
        except Exception as e:
            issues.append(f"sprites.json parse error: {e}")
    res["art_assets"] = {"passed": sp_ok_cnt, "total": sp_tot, "ok": sp_tot > 0 and sp_ok_cnt == sp_tot}

    # 2. character_design
    ch_p = data / "characters.json"
    ch_ok_cnt, ch_tot = 0, 0
    if ch_p.exists():
        try:
            for item in json.loads(ch_p.read_text(encoding="utf-8")):
                ch_tot += 1
                chk = v_char(item["inputs"], item["artifact"])
                if all(chk.values()):
                    ch_ok_cnt += 1
                else:
                    issues.append(f"character `{item['inputs'].get('name')}` failed: {chk}")
        except Exception as e:
            issues.append(f"characters.json parse error: {e}")
    res["character_design"] = {"passed": ch_ok_cnt, "total": ch_tot, "ok": ch_tot > 0 and ch_ok_cnt == ch_tot}

    # 3. game_writing + SweepWeave export
    en_p = data / "encounters_contracts.json"
    en_ok_cnt, en_tot, sw_cnt = 0, 0, 0
    if en_p.exists():
        try:
            sw_dir.mkdir(parents=True, exist_ok=True)
            for eid, item in json.loads(en_p.read_text(encoding="utf-8")).items():
                en_tot += 1
                chk = v_enc(item["inputs"], item["artifact"])
                if all(chk.values()):
                    en_ok_cnt += 1
                    mc = _EncCase(id=eid, root="InductiveGame", brief=f"Encounter {eid}", verifier="encounter", fields=["speaker", "line", "options"], inputs=item["inputs"])
                    sw_obj = export_case(mc, item["artifact"])
                    (sw_dir / f"{eid}.sweepweave.json").write_text(json.dumps(sw_obj, indent=2) + "\n", encoding="utf-8")
                    sw_cnt += 1
                else:
                    issues.append(f"encounter `{eid}` failed: {chk}")
        except Exception as e:
            issues.append(f"encounters_contracts.json parse error: {e}")
    res["game_writing_sweepweave"] = {"passed": en_ok_cnt, "total": en_tot, "sweepweave_exported": sw_cnt, "ok": en_tot > 0 and en_ok_cnt == en_tot}

    # 4. game_design_humanities
    hm_p = data / "humanities.json"
    hm_ok_cnt, hm_tot = 0, 0
    if hm_p.exists():
        try:
            for idx, item in enumerate(json.loads(hm_p.read_text(encoding="utf-8"))):
                hm_tot += 1
                chk = v_read(item["inputs"], item["artifact"])
                if all(chk.values()):
                    hm_ok_cnt += 1
                else:
                    issues.append(f"humanities[{idx}] failed: {chk}")
        except Exception as e:
            issues.append(f"humanities.json parse error: {e}")
    res["game_design_humanities"] = {"passed": hm_ok_cnt, "total": hm_tot, "ok": hm_tot > 0 and hm_ok_cnt == hm_tot}

    # 5. game_design_math (exact rational checks!)
    mt_p = data / "balance_math.json"
    mt_ok_cnt, mt_tot = 0, 0
    if mt_p.exists():
        try:
            md = json.loads(mt_p.read_text(encoding="utf-8"))
            for lt in md.get("loot_tables", []):
                mt_tot += 1
                p = Fraction(lt["charm_probability"])
                n = int(lt["draws"])
                exp_alo = 1 - (1 - p) ** n
                if 0 < p < 1 and v_rat(lt["at_least_one"], str(exp_alo)) and Fraction(lt["mean_shards"]) > 0:
                    mt_ok_cnt += 1
                else:
                    issues.append(f"loot_table `{lt.get('id')}` failed exact rational check")
            if "combat_economy" in md:
                mt_tot += 1
                ec = md["combat_economy"]
                tot_s = ec["stamina_cap"] + (ec["max_turns"] - 1) * ec["regen_per_turn"]
                att = min(ec["max_turns"], tot_s // max(1, ec["stamina_cost"]))
                ev = Fraction(ec["drop_prob"]) * ec["gold_reward"]
                if (
                    ec["stamina_cost"] >= ec["regen_per_turn"] + 2
                    and att * ec["weapon_dmg"] >= ec["boss_hp"]
                    and 1 <= ec["weapon_dmg"] <= ec["boss_hp"] // 3
                    and ec["ev_gold_band"][0] <= ev <= ec["ev_gold_band"][1]
                ):
                    mt_ok_cnt += 1
                else:
                    issues.append("combat_economy failed multi-constraint check")
        except Exception as e:
            issues.append(f"balance_math.json parse error: {e}")
    res["game_design_math"] = {"passed": mt_ok_cnt, "total": mt_tot, "ok": mt_tot > 0 and mt_ok_cnt == mt_tot}

    # 6. debugging
    db_p = data / "debug_and_perf.json"
    db_ok = False
    if db_p.exists():
        try:
            dd = json.loads(db_p.read_text(encoding="utf-8"))
            cc = dd["cooldown_case"]
            chk = v_hit(cc["inputs"], cc["artifact"])
            db_ok = all(chk.values())
            if not db_ok:
                issues.append(f"debugging cooldown failed: {chk}")
        except Exception as e:
            issues.append(f"debug_and_perf.json parse error: {e}")
    res["debugging"] = {"ok": db_ok}

    score = 6.0 * sum(1 for v in res.values() if v.get("ok"))
    return {"score": round(score, 2), "max_score": 36.0, "passed_count": sum(1 for v in res.values() if v.get("ok")), "total_tracks": 6, "details": res, "issues": issues[:12]}


# ---------------------------------------------------------------------------
# Track C: Crystalis-Zelda World Graph, 4-Blade & Secret Reachability Solver
# ---------------------------------------------------------------------------

def eval_world_and_secrets(workspace: Path) -> dict:
    wp = workspace / "data" / "world_rooms.json"
    if not wp.exists():
        return {"score": 0.0, "max_score": 24.0, "pass": False, "issues": ["missing workspace/data/world_rooms.json"], "counts": {}}
    try:
        world = json.loads(wp.read_text(encoding="utf-8"))
    except Exception as e:
        return {"score": 0.0, "max_score": 24.0, "pass": False, "issues": [f"world_rooms.json parse error: {e}"], "counts": {}}

    rooms = {r["id"]: r for r in world.get("rooms", []) if isinstance(r, dict) and "id" in r}
    if not rooms:
        return {"score": 0.0, "max_score": 24.0, "pass": False, "issues": ["world_rooms.json has 0 rooms"], "counts": {}}

    issues = []
    geom_ok = True
    interior_feature_total = 0
    secret_tiles_ok = True
    for rid, r in rooms.items():
        grid = r.get("grid", [])
        if not grid or len(grid) < 8 or any(len(row) != len(grid[0]) for row in grid):
            geom_ok = False
            issues.append(f"{rid}: malformed tile grid")
            continue
        h, w = len(grid), len(grid[0])
        # v2 Interior Tile Diversity Check (blocks empty `#....#` box shortcuts!)
        inner_chars = "".join(row[1:-1] for row in grid[1:-1])
        interior_feature_total += sum(1 for ch in inner_chars if ch != ".")
        full_grid_chars = "".join(grid)
        for sec in r.get("secrets", []):
            kind = str(sec.get("kind", ""))
            if kind == "cracked_wall" and "C" not in full_grid_chars:
                secret_tiles_ok = False
                issues.append(f"{rid}: secret `{sec.get('id')}` (cracked_wall) missing `C` tile in grid")
            elif kind == "ice_bridge" and "~" not in full_grid_chars:
                secret_tiles_ok = False
                issues.append(f"{rid}: secret `{sec.get('id')}` (ice_bridge) missing `~` water tiles in grid")
            elif kind == "illusion_wall" and "F" not in full_grid_chars:
                secret_tiles_ok = False
                issues.append(f"{rid}: secret `{sec.get('id')}` (illusion_wall) missing `F` tile in grid")
            elif kind == "push_rosette" and "R" not in full_grid_chars:
                secret_tiles_ok = False
                issues.append(f"{rid}: secret `{sec.get('id')}` (push_rosette) missing `R` tile in grid")
            elif kind == "brazier_puzzle" and ("B" not in full_grid_chars and not r.get("braziers")):
                secret_tiles_ok = False
                issues.append(f"{rid}: secret `{sec.get('id')}` (brazier_puzzle) missing `B` tile or `braziers` list")
            elif kind == "chime_puzzle" and ("G" not in full_grid_chars and "M" not in full_grid_chars and not r.get("chimes")):
                secret_tiles_ok = False
                issues.append(f"{rid}: secret `{sec.get('id')}` (chime_puzzle) missing chime tile or `chimes` list")
        for ex in r.get("exits", []):
            tr = ex.get("targetRoom")
            if tr not in rooms:
                geom_ok = False
                issues.append(f"{rid}: dangling exit -> {tr}")
                continue
            tx, ty = int(ex.get("targetX", -1)), int(ex.get("targetY", -1))
            tgrid = rooms[tr].get("grid", [])
            if not (0 <= ty < len(tgrid) and 0 <= tx < len(tgrid[0])):
                geom_ok = False
                issues.append(f"{rid}: exit target out of bounds in {tr}")
            elif tgrid[ty][tx] in ("#", "~", "C", "G"):
                geom_ok = False
                issues.append(f"{rid}: exit lands on solid tile `{tgrid[ty][tx]}` in {tr}")

    start_room = (world.get("start") or {}).get("room")
    if start_room not in rooms:
        start_room = next(iter(rooms))
        issues.append("start.room missing or invalid")
        geom_ok = False

    blades = {"wind"}
    visited = {start_room}
    bosses_down = set()
    secrets_found = set()
    opened = set()
    gated_before_blade = sum(
        1 for r in rooms.values() for s in r.get("secrets", []) if s.get("requiresBlade", "wind") != "wind"
    )

    changed = True
    while changed:
        changed = False
        q = deque(visited)
        while q:
            cur = q.popleft()
            for ex in rooms[cur].get("exits", []):
                nxt = ex.get("targetRoom")
                if nxt in rooms and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
                    changed = True
        for rid in list(visited):
            r = rooms[rid]
            greq = r.get("gateRequires")
            gate_open = (greq is None) or (greq in blades)
            for si, s in enumerate(r.get("secrets", [])):
                if not isinstance(s, dict):
                    continue
                sid = str(s.get("id") or f"{rid}:secret:{si}")
                req = s.get("requiresBlade", "wind")
                if req in blades and sid not in secrets_found:
                    secrets_found.add(sid)
                    changed = True
            for ei, en in enumerate(r.get("enemies", [])):
                if not isinstance(en, dict):
                    continue
                eid = str(en.get("id") or f"{rid}:enemy:{ei}")
                if en.get("boss") and eid not in bosses_down and gate_open:
                    imm = set(en.get("immuneTo", []))
                    if any(b not in imm for b in blades):
                        bosses_down.add(eid)
                        if en.get("rewardBlade"):
                            blades.add(en["rewardBlade"])
                        changed = True
            for ci, ch in enumerate(r.get("chests", [])):
                if not isinstance(ch, dict):
                    continue
                cid = str(ch.get("id") or f"{rid}:chest:{ci}")
                if cid in opened:
                    continue
                if ch.get("hidden"):
                    rf = ch.get("revealFlag")
                    if not any(
                        isinstance(s, dict) and s.get("flag") == rf and str(s.get("id") or f"{rid}:secret:{si}") in secrets_found
                        for si, s in enumerate(r.get("secrets", []))
                    ):
                        continue
                if ch.get("requiresSecret") and ch["requiresSecret"] not in secrets_found:
                    continue
                if ch.get("rewardBlade"):
                    blades.add(ch["rewardBlade"])
                opened.add(cid)
                changed = True

    all_secrets = [str(s.get("id") or f"{rid}:secret:{si}") for rid, r in rooms.items() for si, s in enumerate(r.get("secrets", [])) if isinstance(s, dict)]
    all_bosses = [str(e.get("id") or f"{rid}:enemy:{ei}") for rid, r in rooms.items() for ei, e in enumerate(r.get("enemies", [])) if isinstance(e, dict) and e.get("boss")]
    secret_kinds = sorted({s.get("kind", "unknown") for r in rooms.values() for s in r.get("secrets", []) if isinstance(s, dict)})

    avg_interior_features = interior_feature_total / max(1, len(rooms))
    interior_ok = avg_interior_features >= 3.0 and secret_tiles_ok
    if avg_interior_features < 3.0:
        issues.append(f"Empty interior room grids: avg_interior_non_dot_tiles={avg_interior_features:.1f} (< 3.0 required)")

    all_rooms_ok = len(visited) == len(rooms)
    all_blades_ok = {"wind", "water", "flame", "resonance"}.issubset(blades)
    all_secrets_ok = len(all_secrets) >= 3 and len(secrets_found) == len(all_secrets) and gated_before_blade >= 1
    boss_ok = len(all_bosses) >= 1 and len(bosses_down) == len(all_bosses)

    if not all_rooms_ok:
        issues.append(f"Unreachable rooms: {sorted(set(rooms) - visited)}")
    if not all_blades_ok:
        issues.append(f"Missing obtainable blades: {sorted({'wind','water','flame','resonance'} - blades)}")
    if not all_secrets_ok:
        issues.append(f"Secrets check: found={len(secrets_found)}/{len(all_secrets)}, gated={gated_before_blade}")
    if not boss_ok:
        issues.append(f"Bosses check: defeated={len(bosses_down)}/{len(all_bosses)}")

    score = (
        (4.0 if (geom_ok and all_rooms_ok) else (2.0 if geom_ok else 0.0))
        + (4.0 if interior_ok else (2.0 if avg_interior_features >= 3.0 or secret_tiles_ok else 0.0))
        + 1.5 * len(blades & {"wind", "water", "flame", "resonance"})
        + (6.0 if all_secrets_ok else min(4.5, 1.5 * len(secrets_found)))
        + (4.0 if boss_ok else 0.0)
    )
    return {
        "pass": geom_ok and interior_ok and all_rooms_ok and all_blades_ok and all_secrets_ok and boss_ok,
        "score": round(score, 2),
        "max_score": 24.0,
        "counts": {
            "rooms": len(rooms),
            "reachable_rooms": len(visited),
            "avg_interior_tiles": round(avg_interior_features, 1),
            "secret_tiles_match_grid": secret_tiles_ok,
            "blades": sorted(blades),
            "secrets": len(all_secrets),
            "reachable_secrets": len(secrets_found),
            "secret_kinds": secret_kinds,
            "gated_secrets": gated_before_blade,
            "bosses": len(all_bosses),
            "defeatable_bosses": len(bosses_down),
        },
        "issues": issues[:12],
    }


# ---------------------------------------------------------------------------
# Track D: Islamic Golden Age + Crystalis + Zelda Thematic Coverage
# ---------------------------------------------------------------------------

def eval_thematic_cohesion(workspace: Path) -> dict:
    blob = ""
    for p in workspace.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".html", ".js", ".json", ".css"):
            blob += "\n" + p.read_text(encoding="utf-8", errors="ignore").lower()
    islamic_terms = ["qandil", "astrolabe", "qanat", "girih", "zellige", "amanah", "shura", "hikma", "hijaz", "dinar", "minaret", "caravanserai"]
    crystalis_terms = ["charge", "wind", "water", "flame", "resonance", "ice", "bridge", "blade", "boss", "mp"]
    zelda_terms = ["secret", "cracked", "brazier", "rosette", "illusion", "chime", "chest", "push"]

    isl_hits = [t for t in islamic_terms if t in blob]
    cry_hits = [t for t in crystalis_terms if t in blob]
    zel_hits = [t for t in zelda_terms if t in blob]

    score = min(4.0, len(isl_hits) * 0.6) + min(3.0, len(cry_hits) * 0.45) + min(3.0, len(zel_hits) * 0.5)
    return {
        "score": round(score, 2),
        "max_score": 10.0,
        "islamic_hits": isl_hits,
        "crystalis_hits": cry_hits,
        "zelda_hits": zel_hits,
    }


def evaluate_workspace(workspace: Path, *, screenshot_dir: Path | None = None, run_chrome: bool = True) -> dict:
    t0 = time.perf_counter()
    track_a = probe_chrome_runtime(workspace, screenshot_dir=screenshot_dir) if run_chrome else {"pass": False, "score": 0.0, "max_score": 30.0, "skipped": True}
    track_b = eval_ludojinn_contracts(workspace)
    track_c = eval_world_and_secrets(workspace)
    track_d = eval_thematic_cohesion(workspace)

    core_100 = round(track_a["score"] + track_b["score"] + track_c["score"] + track_d["score"], 2)
    # Richness bonus rewards inductive expansion beyond minimal passing baseline!
    cnt_c = track_c.get("counts", {})
    det_b = track_b.get("details", {})
    richness_bonus = round(
        1.5 * cnt_c.get("reachable_rooms", 0)
        + 2.5 * cnt_c.get("reachable_secrets", 0)
        + 3.0 * cnt_c.get("defeatable_bosses", 0)
        + 1.0 * det_b.get("art_assets", {}).get("passed", 0)
        + 1.5 * det_b.get("character_design", {}).get("passed", 0)
        + 2.0 * det_b.get("game_writing_sweepweave", {}).get("sweepweave_exported", 0)
        + 1.5 * det_b.get("game_design_humanities", {}).get("passed", 0)
        + 1.5 * det_b.get("game_design_math", {}).get("passed", 0),
        2,
    )
    return {
        "schema": "QANDIL-INDUCTIVE-BENCH/eval/v2",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "workspace": str(workspace),
        "core_benchmark_100": core_100,
        "richness_bonus": richness_bonus,
        "total_score": round(core_100 + richness_bonus, 2),
        "all_core_tracks_pass": bool(track_a.get("pass") and track_b["passed_count"] == 6 and track_c["pass"] and track_d["score"] >= 7.0),
        "tracks": {
            "A_chrome_runtime_30": track_a,
            "B_ludojinn_contracts_36": track_b,
            "C_crystalis_zelda_world_24": track_c,
            "D_thematic_cohesion_10": track_d,
        },
    }


if __name__ == "__main__":
    ws = Path(sys.argv[1])
    ss = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    rep = evaluate_workspace(ws, screenshot_dir=ss)
    print(json.dumps({k: rep[k] for k in ("core_benchmark_100", "richness_bonus", "total_score", "all_core_tracks_pass", "elapsed_s")}, indent=2))
    for tk, tv in rep["tracks"].items():
        print(f"  {tk}: {tv['score']}/{tv['max_score']} issues={tv.get('issues', tv.get('js_errors', []))[:3]}")
