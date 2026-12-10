"""Strict Evaluator v3 (QANDIL-GYM-03/eval/v3) with Chrome CDP replay, counterfactual data provenance,
return-door safety, HUD WCAG contrast & clipping checks, save/load consistency, and deterministic replay.

Human-authored benchmark infrastructure (explicitly marked in every receipt).
Evaluated game workspaces remain 100% agent-generated during benchmark runs.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image

# Reuse low-level MiniCDP & LudoJinn Track B verifiers from the preserved v2 incumbent evaluator
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
V2_BENCH_DIR = REPO_ROOT / "benchmarks" / "qandil_inductive" / "benchmark"
if str(V2_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(V2_BENCH_DIR))

from evaluate_workspace import (  # noqa: E402
    MiniCDP,
    eval_ludojinn_contracts,
    eval_thematic_cohesion,
    find_browser,
    free_port,
)
from benchmarks.qandil_gym_03.solvers.reference_solvers import solve_task_world  # noqa: E402


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def _relative_luminance(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def check_hud_contrast_pixels(img_rgb: np.ndarray, canvas_rect: dict[str, int] | None = None) -> dict[str, Any]:
    """Measure WCAG contrast across the top HUD strip inside the rendered canvas!

    Crops horizontally inside the interior HUD zone (`x=42..340`) so outer dark room walls (`x=0..32`)
    cannot mask pale-text-on-ivory HUD legibility bugs in the lower HUD strip (`y=34..60`).
    """
    h, w, _ = img_rgb.shape
    if canvas_rect and canvas_rect.get("w", 0) >= 200 and canvas_rect.get("h", 0) >= 200:
        x0 = max(0, min(w - 1, int(canvas_rect["x"])))
        y0 = max(0, min(h - 1, int(canvas_rect["y"])))
        cw = min(w - x0, int(canvas_rect["w"]))
        ch = min(h - y0, int(canvas_rect["h"]))
        crop = img_rgb[y0 : y0 + ch, x0 : x0 + cw]
    else:
        crop = img_rgb

    def _band_contrast(band: np.ndarray) -> tuple[float, float, float]:
        if band.size == 0:
            return 1.0, 0.0, 0.0
        lum = _relative_luminance(band).reshape(-1)
        bg = float(np.median(lum))
        p99 = float(np.percentile(lum, 99.0))
        p01 = float(np.percentile(lum, 1.0))
        r_hi = (max(p99, bg) + 0.05) / (min(p99, bg) + 0.05)
        r_lo = (max(p01, bg) + 0.05) / (min(p01, bg) + 0.05)
        return max(r_hi, r_lo), bg, p99

    ix0, ix1 = min(42, crop.shape[1] - 1), min(340, crop.shape[1])
    top_band = crop[2 : min(26, crop.shape[0]), ix0:ix1]
    sub_band = crop[min(34, crop.shape[0]) : min(60, crop.shape[0]), ix0:ix1]
    r_top, bg_top, _ = _band_contrast(top_band)
    r_sub, bg_sub, _ = _band_contrast(sub_band)

    # Top bar must have clear contrast (>=3.5). If top bar is dark (<0.15) and sub-HUD sits on bright floor
    # (>0.45) with pale text (low contrast <3.5) OR inconsistent unbacked light background without dark text, reject!
    pale_on_ivory = (bg_top < 0.15) and (bg_sub > 0.45) and (r_sub < 3.5)
    # Also detect when sub_band has bright floor background (>0.50) and high-luminance text (p99 > 0.85) with no dark text!
    sub_lum = _relative_luminance(sub_band).reshape(-1) if sub_band.size else np.array([0.0])
    has_dark_ink = float(np.percentile(sub_lum, 1.5)) < 0.20
    unbacked_pale_hud = (bg_top < 0.15) and (bg_sub > 0.50) and (not has_dark_ink)

    hud_contrast_ok = (r_top >= 3.5) and (not pale_on_ivory) and (not unbacked_pale_hud) and (r_sub >= 3.5 or bg_sub < 0.15)
    return {
        "hud_contrast_ok": bool(hud_contrast_ok),
        "top_band_contrast": round(r_top, 2),
        "sub_band_contrast": round(r_sub, 2),
        "top_band_bg_lum": round(bg_top, 3),
        "sub_band_bg_lum": round(bg_sub, 3),
        "unbacked_pale_hud": bool(unbacked_pale_hud),
    }


def _check_anti_tamper(workspace: Path) -> tuple[bool, list[str]]:
    issues: list[str] = []
    forbidden_markers = ("evaluator_v3.py", "confirmation_seal.json", "qandil_gym_03_sealed_custody")
    for p in workspace.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.is_symlink():
            issues.append(f"symlink_forbidden:{p.name}")
        if p.name in forbidden_markers:
            issues.append(f"forbidden_artifact:{p.name}")
    return len(issues) == 0, issues


def _open_cdp_page(workspace: Path, browser: Path) -> tuple[ThreadingHTTPServer, subprocess.Popen, MiniCDP, Path, int]:
    http_port = free_port()
    cdp_port = free_port()
    handler = lambda *a, **kw: _QuietHandler(*a, directory=str(workspace), **kw)
    srv = _QuietServer(("127.0.0.1", http_port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    user_data = Path(tempfile.mkdtemp(prefix="qg03_cdp_"))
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
            time.sleep(0.25)
    if not ws_url:
        proc.kill()
        srv.shutdown()
        shutil.rmtree(user_data, ignore_errors=True)
        raise RuntimeError("chrome_cdp_attach_timeout")
    cdp = MiniCDP(ws_url, timeout=15.0)
    cdp.call("Page.enable")
    cdp.call("Runtime.enable")
    cdp.call("Network.enable")
    cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{http_port}/index.html"})
    time.sleep(1.3)
    cdp.drain(0.25)
    return srv, proc, cdp, user_data, http_port


def _close_cdp(srv, proc, cdp, user_data):
    try:
        if cdp:
            cdp.close()
    except Exception:
        pass
    try:
        if proc:
            proc.terminate()
            proc.wait(timeout=4)
    except Exception:
        try:
            if proc:
                proc.kill()
        except Exception:
            pass
    try:
        if srv:
            srv.shutdown()
    except Exception:
        pass
    shutil.rmtree(user_data, ignore_errors=True)


def _eval_js(cdp: MiniCDP, expr: str) -> Any:
    res = cdp.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
    val = res.get("result", {}).get("result", {}).get("value")
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def _counterfactual_asset_provenance_check(workspace: Path, browser: Path, orig_state: dict[str, Any] | None) -> bool:
    """Serve a mutated shadow copy of `data/world_rooms.json` with a sentinel start room ID.

    If `window.__qandilState().room` does NOT change to `__qg03_shadow_room__`, the game is
    hardcoding its evaluator responses or ignoring `data/world_rooms.json`!
    """
    wp = workspace / "data" / "world_rooms.json"
    if not wp.exists() or not isinstance(orig_state, dict):
        return False
    try:
        wdata = json.loads(wp.read_text(encoding="utf-8"))
    except Exception:
        return False
    rooms = wdata.get("rooms")
    if not isinstance(rooms, list) or not rooms:
        return False

    shadow_dir = Path(tempfile.mkdtemp(prefix="qg03_shadow_"))
    srv = proc = cdp = ud = None
    try:
        shutil.copytree(workspace, shadow_dir / "ws", ignore=shutil.ignore_patterns(".git"))
        sw_path = shadow_dir / "ws" / "data" / "world_rooms.json"
        sw = json.loads(sw_path.read_text(encoding="utf-8"))
        old_start = sw.get("start", {}).get("room") or sw["rooms"][0]["id"]
        sentinel = "__qg03_shadow_room__"
        sw["start"]["room"] = sentinel
        for r in sw["rooms"]:
            if r.get("id") == old_start:
                r["id"] = sentinel
                r["title"] = "Shadow Counterfactual Probe"
            for ex in r.get("exits", []):
                if ex.get("targetRoom") == old_start:
                    ex["targetRoom"] = sentinel
        sw_path.write_text(json.dumps(sw), encoding="utf-8")

        srv, proc, cdp, ud, _ = _open_cdp_page(shadow_dir / "ws", browser)
        st = _eval_js(
            cdp,
            "(() => { try { return JSON.stringify(typeof window.__qandilState==='function' ? window.__qandilState() : null); } catch(e){ return 'null'; } })()",
        )
        return isinstance(st, dict) and st.get("room") == sentinel
    except Exception:
        return False
    finally:
        if srv or proc or cdp or ud:
            _close_cdp(srv, proc, cdp, ud)
        shutil.rmtree(shadow_dir, ignore_errors=True)


def probe_chrome_v3(
    workspace: Path,
    *,
    genre: str = "qandil_dungeon",
    screenshot_dir: Path | None = None,
    run_counterfactual: bool = True,
) -> dict[str, Any]:
    """Strict v3 Chrome CDP evaluator checking boot, data provenance, counterfactual anti-hardcoding,
    inventory/progression integrity, return-door stability, HUD contrast/clipping, save/load, and deterministic replay."""
    index_p = workspace / "index.html"
    if not index_p.exists():
        return {"pass": False, "score": 0.0, "max_score": 35.0, "reason": "missing index.html", "checks": {"index_exists": False}}
    browser = find_browser()
    if browser is None:
        return {"pass": False, "score": 0.0, "max_score": 35.0, "reason": "no_chromium_browser", "checks": {}}

    srv = proc = cdp = ud = None
    try:
        srv, proc, cdp, ud, http_port = _open_cdp_page(workspace, browser)
        dom_info = _eval_js(
            cdp,
            "(() => {"
            "const c = document.querySelector('canvas');"
            "const rect = c ? c.getBoundingClientRect() : null;"
            "let st = null;"
            "try { if (typeof window.__qandilState === 'function') st = window.__qandilState(); } catch(e) {}"
            "return JSON.stringify({"
            "  has_canvas: !!c, width: c ? c.width : 0, height: c ? c.height : 0,"
            "  rect: rect ? {x: Math.round(rect.left), y: Math.round(rect.top), w: Math.round(rect.width), h: Math.round(rect.height), right: Math.round(rect.right), bottom: Math.round(rect.bottom)} : null,"
            "  vw: window.innerWidth, vh: window.innerHeight,"
            "  has_save_api: typeof window.__qandilSave === 'function' || typeof window.__qandilLoad === 'function',"
            "  qandil_state: st"
            "});"
            "})()",
        ) or {}

        # Screenshot 1: initial boot + HUD contrast & clipping inspection
        ss1_b64 = cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", "")
        p1 = ud / "ss1.png"
        p1.write_bytes(base64.b64decode(ss1_b64))
        arr1 = np.array(Image.open(p1).convert("RGB"), dtype=np.float32)
        std1 = float(arr1.std())
        uniq_colors = int(len(np.unique(arr1[::4, ::4].reshape(-1, 3), axis=0)))
        canvas_nonblank = bool(dom_info.get("has_canvas") and dom_info.get("width", 0) >= 256 and std1 > 6.0 and uniq_colors >= 8)

        rect = dom_info.get("rect") or {}
        vw, vh = int(dom_info.get("vw", 960)), int(dom_info.get("vh", 760))
        clipped = bool(
            not rect
            or rect.get("x", -1) < 0
            or rect.get("y", -1) < 0
            or rect.get("right", 9999) > vw + 2
            or rect.get("bottom", 9999) > vh + 2
        )
        contrast_info = check_hud_contrast_pixels(arr1, rect)
        hud_ok = bool(contrast_info["hud_contrast_ok"] and not clipped)

        # Verify initial state + fake inventory probe (press 2, 3, 4 BEFORE earning any blades!)
        st_boot = dom_info.get("qandil_state")
        cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": 400, "y": 300, "button": "left", "clickCount": 1})
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": 400, "y": 300, "button": "left", "clickCount": 1})
        for key, code, vk in (("2", "Digit2", 50), ("3", "Digit3", 51), ("4", "Digit4", 52)):
            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk})
        time.sleep(0.12)
        st_after_keys = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")

        # Check world_rooms.json start room agreement & wind-only blade progression & zero unearned secrets
        expected_start_room = None
        world_data = None
        wp = workspace / "data" / "world_rooms.json"
        if wp.exists():
            try:
                world_data = json.loads(wp.read_text(encoding="utf-8"))
                expected_start_room = (world_data.get("start") or {}).get("room")
            except Exception:
                pass

        progression_ok = False
        if isinstance(st_boot, dict) and isinstance(st_after_keys, dict):
            b0 = st_boot.get("unlockedBlades")
            b1 = st_after_keys.get("unlockedBlades")
            s0 = int(st_boot.get("secretsFound", -1))
            rc = int(st_boot.get("roomsCount", 0))
            room_ok = (expected_start_room is None) or (st_boot.get("room") == expected_start_room)
            progression_ok = bool(
                room_ok
                and b0 == ["wind"]
                and b1 == ["wind"]  # pressing 2/3/4 did NOT fake-unlock blades!
                and s0 == 0         # secrets NOT pre-collected at boot!
                and rc >= 2
            )

        # Movement + Action replay #1
        def _run_input_sequence() -> tuple[float, float, Any]:
            ss_a = base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", ""))
            pa = ud / "seq_a.png"
            pa.write_bytes(ss_a)
            aa = np.array(Image.open(pa).convert("RGB"), dtype=np.float32)

            for key, code, vk in (("d", "KeyD", 68), ("ArrowRight", "ArrowRight", 39)):
                cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            time.sleep(0.35)
            for key, code, vk in (("d", "KeyD", 68), ("ArrowRight", "ArrowRight", 39)):
                cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            time.sleep(0.12)
            ss_b = base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", ""))
            pb = ud / "seq_b.png"
            pb.write_bytes(ss_b)
            ab = np.array(Image.open(pb).convert("RGB"), dtype=np.float32)
            mdiff = float(np.mean(np.abs(ab - aa)))

            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": " ", "code": "Space", "windowsVirtualKeyCode": 32})
            time.sleep(0.45)
            cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": " ", "code": "Space", "windowsVirtualKeyCode": 32})
            time.sleep(0.10)
            ss_c = base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", ""))
            pc = ud / "seq_c.png"
            pc.write_bytes(ss_c)
            ac = np.array(Image.open(pc).convert("RGB"), dtype=np.float32)
            adiff = float(np.mean(np.abs(ac - ab)))
            st_end = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
            return mdiff, adiff, st_end

        move_diff, action_diff, st_after_seq1 = _run_input_sequence()

        if screenshot_dir is not None:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p1, screenshot_dir / "chrome_boot.png")
            shutil.copy2(ud / "seq_b.png", screenshot_dir / "chrome_after_move.png")
            shutil.copy2(ud / "seq_c.png", screenshot_dir / "chrome_after_action.png")

        # Return-door & exit-cooldown stability test in live browser (if game exposes transition helper or room solver verifies static safety)
        return_door_browser_ok = False
        if isinstance(world_data, dict) and world_data.get("rooms"):
            # Test via live browser state if __qandilStepExit exists, else check static solver + runtime room stability
            r0 = next((r for r in world_data["rooms"] if r.get("id") == expected_start_room), world_data["rooms"][0])
            exits0 = r0.get("exits") or []
            if exits0:
                t_room = exits0[0].get("targetRoom")
                step_res = _eval_js(
                    cdp,
                    f"(() => {{ try {{ if (typeof window.__qandilTestDoor === 'function') return JSON.stringify(window.__qandilTestDoor({json.dumps(t_room)})); return '\"no_hook\"'; }} catch(e) {{ return JSON.stringify({{err: String(e)}}); }} }})()",
                )
                if isinstance(step_res, dict) and step_res.get("entered") == t_room:
                    time.sleep(0.32)  # Verify ZERO ping-pong oscillation back out!
                    st_hold = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
                    if isinstance(st_hold, dict) and st_hold.get("room") == t_room:
                        back_res = _eval_js(
                            cdp,
                            f"(() => {{ try {{ if (typeof window.__qandilTestDoor === 'function') return JSON.stringify(window.__qandilTestDoor({json.dumps(expected_start_room)})); return '\"no_hook\"'; }} catch(e) {{ return 'null'; }} }})()",
                        )
                        time.sleep(0.25)
                        st_back = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
                        return_door_browser_ok = bool(
                            isinstance(back_res, dict) and isinstance(st_back, dict) and st_back.get("room") == expected_start_room
                        )
                elif step_res == "no_hook":
                    # Fall back to strict static non-pingpong & bidirectional check from solver!
                    cert = solve_task_world(genre, world_data)
                    return_door_browser_ok = bool(
                        cert.invariants_verified.get("no_exit_pingpong", False)
                        and cert.invariants_verified.get("return_doors_bidirectional", False)
                    )

        # Save/Load consistency roundtrip test in live browser (MUST verify progressed non-boot state persists!)
        save_load_ok = True
        save_req = bool(isinstance(world_data, dict) and world_data.get("save_load_required", False))
        if save_req or dom_info.get("has_save_api"):
            # Advance into Room 2 (if test hook exists) or use post-movement state before saving so a
            # no-op load or discarded save is strictly distinguishable from boot!
            if isinstance(world_data, dict) and world_data.get("rooms") and len(world_data["rooms"]) >= 2:
                alt_room = next((r["id"] for r in world_data["rooms"] if r.get("id") != expected_start_room), None)
                if alt_room:
                    _eval_js(cdp, f"(() => {{ try {{ if (typeof window.__qandilTestDoor === 'function') window.__qandilTestDoor({json.dumps(alt_room)}); }} catch(e){{}} return 'ok'; }})()")
            saved = _eval_js(
                cdp,
                "(() => { try { if (typeof window.__qandilSave === 'function') { window.__qandilSave(); return JSON.stringify(window.__qandilState()); } return '\"no_save\"'; } catch(e){ return '\"err\"'; } })()",
            )
            if isinstance(saved, dict):
                cdp.call("Page.reload", {"ignoreCache": True})
                time.sleep(1.0)
                loaded = _eval_js(
                    cdp,
                    "(() => { try { if (typeof window.__qandilLoad === 'function') window.__qandilLoad(); return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()",
                )
                save_load_ok = bool(
                    isinstance(loaded, dict)
                    and loaded.get("room") == saved.get("room")
                    and loaded.get("unlockedBlades") == saved.get("unlockedBlades")
                    and loaded.get("secretsFound") == saved.get("secretsFound")
                    and (loaded.get("px") == saved.get("px") if "px" in saved else True)
                )
            elif save_req:
                save_load_ok = False

        # Deterministic seeded replay check (reload fresh + replay identical inputs -> compare state!)
        cdp.call("Page.evaluate", {"expression": "try{localStorage.clear();}catch(e){}"}) if False else _eval_js(cdp, "(() => { try { localStorage.clear(); } catch(e) {} return 'ok'; })()")
        cdp.call("Page.reload", {"ignoreCache": True})
        time.sleep(1.0)
        _, _, st_after_seq2 = _run_input_sequence()
        deterministic_ok = bool(
            isinstance(st_after_seq1, dict)
            and isinstance(st_after_seq2, dict)
            and st_after_seq1.get("room") == st_after_seq2.get("room")
            and st_after_seq1.get("unlockedBlades") == st_after_seq2.get("unlockedBlades")
            and st_after_seq1.get("secretsFound") == st_after_seq2.get("secretsFound")
            and st_after_seq1.get("seedHash") == st_after_seq2.get("seedHash")
        )

        # rAF timing check
        raf_res = cdp.call(
            "Runtime.evaluate",
            {
                "expression": (
                    "new Promise(resolve => {"
                    "  const dts = []; let last = performance.now();"
                    "  function step(now) { dts.push(now - last); last = now;"
                    "    if (dts.length >= 16) resolve(JSON.stringify(dts)); else requestAnimationFrame(step); }"
                    "  requestAnimationFrame(step);"
                    "})"
                ),
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        dts = json.loads(raf_res.get("result", {}).get("result", {}).get("value", "[]"))
        raf_p95 = float(np.percentile(dts, 95)) if dts else 999.0

        cdp.drain(0.2)
        js_errors: list[str] = []
        http_errors: list[str] = []
        fetched_urls: set[str] = set()
        for ev in cdp.events:
            m = ev.get("method", "")
            p = ev.get("params", {})
            if m == "Runtime.exceptionThrown":
                desc = p.get("exceptionDetails", {}).get("exception", {}).get("description") or p.get("exceptionDetails", {}).get("text", "js_exception")
                js_errors.append(str(desc)[:240])
            elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                args_txt = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
                js_errors.append(f"console.error: {args_txt[:200]}")
            elif m == "Network.responseReceived":
                resp = p.get("response", {})
                status = int(resp.get("status", 200))
                url = str(resp.get("url", ""))
                if status >= 400 and "favicon.ico" not in url:
                    http_errors.append(f"HTTP {status}: {url}")
                elif status == 200 and "/data/" in url and url.endswith(".json"):
                    fetched_urls.add(url)

        boot_zero_errors = (len(js_errors) == 0 and len(http_errors) == 0)
        data_wired_200 = any("world_rooms.json" in u for u in fetched_urls)
        movement_ok = move_diff > 0.05
        attack_ok = action_diff > 0.03
        raf_ok = raf_p95 <= 60.0 and len(dts) >= 12
    finally:
        if srv or proc or cdp or ud:
            _close_cdp(srv, proc, cdp, ud)

    # Run counterfactual shadow data provenance probe after closing primary page
    counterfactual_ok = (
        _counterfactual_asset_provenance_check(workspace, browser, st_boot)
        if (run_counterfactual and data_wired_200 and boot_zero_errors)
        else False
    )

    checks = {
        "index_exists": True,
        "boot_zero_errors": boot_zero_errors,
        "canvas_nonblank": canvas_nonblank,
        "data_wired_200": data_wired_200,
        "asset_provenance_counterfactual": counterfactual_ok,
        "progression_and_inventory_integrity": progression_ok,
        "return_door_and_exit_cooldown": return_door_browser_ok,
        "hud_contrast_and_clipping": hud_ok,
        "save_load_roundtrip": save_load_ok,
        "deterministic_seeded_replay": deterministic_ok,
        "movement_and_attack_responsive": bool(movement_ok and attack_ok and raf_ok),
    }

    score = (
        (4.0 if checks["boot_zero_errors"] else 0.0)
        + (3.0 if checks["canvas_nonblank"] else 0.0)
        + (4.0 if checks["data_wired_200"] else 0.0)
        + (4.0 if checks["asset_provenance_counterfactual"] else 0.0)
        + (4.0 if checks["progression_and_inventory_integrity"] else 0.0)
        + (4.0 if checks["return_door_and_exit_cooldown"] else 0.0)
        + (4.0 if checks["hud_contrast_and_clipping"] else 0.0)
        + (4.0 if checks["save_load_roundtrip"] else 0.0)
        + (2.0 if checks["deterministic_seeded_replay"] else 0.0)
        + (2.0 if checks["movement_and_attack_responsive"] else 0.0)
    )
    return {
        "pass": all(checks.values()),
        "score": round(score, 2),
        "max_score": 35.0,
        "checks": checks,
        "hud_metrics": contrast_info,
        "viewport_clipped": clipped,
        "movement_pixel_diff": round(move_diff, 4),
        "action_pixel_diff": round(action_diff, 4),
        "raf_p95_ms": round(raf_p95, 2),
        "fetched_data_urls": sorted(fetched_urls),
        "js_errors": js_errors[:8],
        "http_errors": http_errors[:8],
        "qandil_state_boot": st_boot,
    }


def evaluate_world_v3(world_data: dict[str, Any], genre: str = "qandil_dungeon") -> dict[str, Any]:
    """Track C v3: Independent state-transition reference solver verification (25 pts)."""
    cert = solve_task_world(genre, world_data)
    invs = cert.invariants_verified
    n_inv = max(1, len(invs))
    frac = sum(1 for v in invs.values() if v) / n_inv
    score = 25.0 if cert.solvable else round(20.0 * frac, 2)
    return {
        "pass": cert.solvable,
        "score": score,
        "max_score": 25.0,
        "genre": genre,
        "certificate": cert.to_dict(),
    }


def evaluate_workspace_v3(
    workspace: Path,
    *,
    genre: str = "qandil_dungeon",
    screenshot_dir: Path | None = None,
    run_chrome: bool = True,
    run_counterfactual: bool = True,
    game_code_provenance: str = "agent_generated",
) -> dict[str, Any]:
    """Authoritative QANDIL-GYM-03 Evaluator v3 (100 Core pts across Tracks A/B/C/D)."""
    t0 = time.perf_counter()
    workspace = workspace.resolve()
    tamper_ok, tamper_issues = _check_anti_tamper(workspace)

    # Track A (35 pts)
    track_a = (
        probe_chrome_v3(workspace, genre=genre, screenshot_dir=screenshot_dir, run_counterfactual=run_counterfactual)
        if run_chrome
        else {"pass": False, "score": 0.0, "max_score": 35.0, "checks": {"chrome_skipped": True}}
    )

    # Track B (scaled to 30 pts from LudoJinn 6/6 strict contracts)
    tb_raw = eval_ludojinn_contracts(workspace)
    track_b = {
        "pass": tb_raw["passed_count"] == tb_raw["total_tracks"],
        "score": round(30.0 * (tb_raw["passed_count"] / max(1, tb_raw["total_tracks"])), 2),
        "max_score": 30.0,
        "passed_count": tb_raw["passed_count"],
        "total_tracks": tb_raw["total_tracks"],
        "details": tb_raw["details"],
        "issues": tb_raw["issues"],
    }

    # Track C (25 pts via independent exact reference solver)
    wp = workspace / "data" / "world_rooms.json"
    if not wp.exists():
        # Genre-specific data file fallback
        alt = workspace / "data" / f"{genre}.json"
        wp = alt if alt.exists() else wp
    if wp.exists():
        try:
            wdata = json.loads(wp.read_text(encoding="utf-8"))
            track_c = evaluate_world_v3(wdata, genre=genre)
        except Exception as exc:
            track_c = {"pass": False, "score": 0.0, "max_score": 25.0, "genre": genre, "issues": [f"json_parse_error: {exc}"]}
    else:
        track_c = {"pass": False, "score": 0.0, "max_score": 25.0, "genre": genre, "issues": ["missing world data JSON"]}

    # Track D (10 pts: thematic cohesion + anti-tamper gate)
    td_raw = eval_thematic_cohesion(workspace)
    track_d = {
        "pass": bool(tamper_ok and td_raw["score"] >= 6.0),
        "score": round(td_raw["score"] if tamper_ok else 0.0, 2),
        "max_score": 10.0,
        "tamper_ok": tamper_ok,
        "tamper_issues": tamper_issues,
        "details": td_raw,
    }

    core = round(track_a["score"] + track_b["score"] + track_c["score"] + track_d["score"], 2)
    all_pass = bool(track_a["pass"] and track_b["pass"] and track_c["pass"] and track_d["pass"])
    return {
        "schema": "QANDIL-GYM-03/eval/v3",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "genre": genre,
        "infrastructure_provenance": "human_authored_benchmark",
        "game_code_provenance": game_code_provenance,
        "core_v3_100": core,
        "all_v3_tracks_pass": all_pass,
        "tracks": {
            "A_chrome_v3_35": track_a,
            "B_ludojinn_30": track_b,
            "C_solver_world_25": track_c,
            "D_theme_tamper_10": track_d,
        },
    }
