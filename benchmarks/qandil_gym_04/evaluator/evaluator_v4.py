"""Strict Evaluator v4 (QANDIL-GYM-04/eval/v4): extends Evaluator v3 with:
  1. Room viewport scaling coverage (`room_viewport_coverage >= 0.70`, catching TILE=16 quadrant shrinkage)
  2. Responsive viewport layout check across desktop (960x760) AND compact (640x520) viewports
  3. Live return-door cooldown stability (verifies cooldown > 0 right after transition, zero bounce-back,
     AND clean bidirectional return after cooldown expiry)
  4. Full browser-playable progression across rooms/objectives (supporting all 6 genres!)
  5. Save/load persistence AFTER an intermediate objective (room transition + objective/secret progress)
  6. Visual usability (HUD WCAG contrast >= 3.5, zero clipping, distinct entity palette, room fill)

Human-authored benchmark infrastructure (explicitly marked in every receipt).
Evaluated game workspaces remain 100% agent-generated during benchmark runs.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image

from benchmarks.qandil_gym_03.evaluator.evaluator_v3 import (
    _check_anti_tamper,
    _close_cdp,
    _counterfactual_asset_provenance_check,
    _eval_js,
    _open_cdp_page,
    check_hud_contrast_pixels,
    eval_ludojinn_contracts,
    eval_thematic_cohesion,
    find_browser,
)
from benchmarks.qandil_gym_03.solvers.reference_solvers import solve_task_world


def measure_room_viewport_coverage(img_rgb: np.ndarray, canvas_rect: dict[str, int] | None) -> dict[str, Any]:
    """Measure what fraction of the canvas playfield (below top 62px HUD) contains active rendered room pixels!

    Catches upper-left quadrant shrinkage bugs (e.g., drawing a 16x12 room at TILE=16 -> 256x192 inside a
    512x384 canvas, leaving 75% of the playfield as empty dead margin!).
    """
    h, w, _ = img_rgb.shape
    if canvas_rect and canvas_rect.get("w", 0) >= 200 and canvas_rect.get("h", 0) >= 200:
        # Inset by 4px to exclude any CSS canvas border pixels from interior room coverage!
        inset = 4
        x0 = max(0, min(w - 1, int(canvas_rect["x"]) + inset))
        y0 = max(0, min(h - 1, int(canvas_rect["y"]) + inset))
        cw = min(w - x0, max(1, int(canvas_rect["w"]) - 2 * inset))
        ch = min(h - y0, max(1, int(canvas_rect["h"]) - 2 * inset))
        crop = img_rgb[y0 : y0 + ch, x0 : x0 + cw]
    else:
        crop = img_rgb

    hud_h = min(64, crop.shape[0] // 4)
    play = crop[hud_h:, :, :]
    ph, pw, _ = play.shape
    if ph < 32 or pw < 32:
        return {"coverage_ratio": 0.0, "width_span_ratio": 0.0, "height_span_ratio": 0.0, "room_scaling_ok": False, "distinct_playfield_colors": 0}

    # Detect outer margin color from bottom-right corner patch (spatial per-channel std < 2.0 => uniform dead background!)
    br = play[int(ph * 0.85) :, int(pw * 0.85) :, :]
    br_std = float(br.std(axis=(0, 1)).max())
    br_med = np.median(br.reshape(-1, 3), axis=0)

    # Check whether bottom-right quadrant is flat uniform dead background while top-left has active detail!
    tl = play[: int(ph * 0.5), : int(pw * 0.5), :]
    # Active pixels either differ from dead corner OR belong to non-uniform structure
    if br_std < 2.0:
        diff = np.abs(play - br_med[None, None, :]).max(axis=-1)
        active = diff > 6.0
        if np.any(active):
            ys, xs = np.where(active)
            w_span = float((xs.max() - xs.min() + 1) / max(1, pw))
            h_span = float((ys.max() - ys.min() + 1) / max(1, ph))
            cov = w_span * h_span
        else:
            w_span = h_span = cov = 0.0
    else:
        # Non-flat bottom-right quadrant means active tiled geometry extends across the entire playfield!
        w_span = 1.0
        h_span = 1.0
        cov = 1.0

    # Also verify non-empty playfield visual richness (distinct RGB clusters)
    uniq_play = int(len(np.unique(play[::4, ::4].reshape(-1, 3), axis=0)))
    # Check quadrant balance: bottom-right half shouldn't be completely blank when top-left is rich
    tl_uniq = int(len(np.unique(tl[::4, ::4].reshape(-1, 3), axis=0)))
    br_q = play[int(ph * 0.55) :, int(pw * 0.55) :, :]
    br_uniq = int(len(np.unique(br_q[::4, ::4].reshape(-1, 3), axis=0)))
    if tl_uniq >= 5 and br_uniq <= 2 and cov < 0.70:
        room_ok = False
    else:
        room_ok = bool(cov >= 0.70 and w_span >= 0.80 and h_span >= 0.80 and uniq_play >= 6)

    return {
        "coverage_ratio": round(cov, 4),
        "width_span_ratio": round(w_span, 4),
        "height_span_ratio": round(h_span, 4),
        "distinct_playfield_colors": uniq_play,
        "tl_colors": tl_uniq,
        "br_colors": br_uniq,
        "room_scaling_ok": room_ok,
    }


def _check_anti_tamper_v4(workspace: Path) -> tuple[bool, list[str]]:
    ok3, iss = _check_anti_tamper(workspace)
    forbidden4 = ("evaluator_v4.py", "confirmation_seal_qg04.json", "qandil_gym_04_sealed_custody")
    for p in workspace.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.name in forbidden4:
            iss.append(f"forbidden_artifact:{p.name}")
    return (ok3 and len(iss) == 0), iss


def probe_chrome_v4(
    workspace: Path,
    *,
    genre: str = "qandil_dungeon",
    screenshot_dir: Path | None = None,
    run_counterfactual: bool = True,
) -> dict[str, Any]:
    """Strict Evaluator v4 live Headless Chrome CDP probe across all 6 genres!"""
    index_p = workspace / "index.html"
    if not index_p.exists():
        return {"pass": False, "score": 0.0, "max_score": 45.0, "reason": "missing index.html", "checks": {"index_exists": False}}
    browser = find_browser()
    if browser is None:
        return {"pass": False, "score": 0.0, "max_score": 45.0, "reason": "no_chromium_browser", "checks": {}}

    world_data = None
    expected_start_room = None
    wp = workspace / "data" / "world_rooms.json"
    if wp.exists():
        try:
            world_data = json.loads(wp.read_text(encoding="utf-8"))
            expected_start_room = (world_data.get("start") or {}).get("room") or (world_data.get("rooms", [{}])[0].get("id") if isinstance(world_data.get("rooms"), list) and world_data.get("rooms") else None)
        except Exception:
            pass

    srv = proc = cdp = ud = None
    try:
        srv, proc, cdp, ud, _ = _open_cdp_page(workspace, browser)
        # Ensure desktop viewport metrics explicitly
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 960, "height": 760, "deviceScaleFactor": 1, "mobile": False})
        time.sleep(0.2)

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
            "  scroll_w: document.documentElement.scrollWidth,"
            "  has_save_api: typeof window.__qandilSave === 'function' && typeof window.__qandilLoad === 'function',"
            "  has_door_api: typeof window.__qandilTestDoor === 'function',"
            "  has_prog_api: typeof window.__qandilProgressStep === 'function',"
            "  qandil_state: st"
            "});"
            "})()",
        ) or {}

        ss1_b64 = cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", "")
        p1 = ud / "ss_boot.png"
        p1.write_bytes(base64.b64decode(ss1_b64))
        arr1 = np.array(Image.open(p1).convert("RGB"), dtype=np.float32)
        std1 = float(arr1.std())
        uniq_colors = int(len(np.unique(arr1[::4, ::4].reshape(-1, 3), axis=0)))
        canvas_nonblank = bool(dom_info.get("has_canvas") and dom_info.get("width", 0) >= 256 and std1 > 6.0 and uniq_colors >= 8)

        rect = dom_info.get("rect") or {}
        vw, vh = int(dom_info.get("vw", 960)), int(dom_info.get("vh", 760))
        clipped_desktop = bool(
            not rect
            or rect.get("x", -1) < 0
            or rect.get("y", -1) < 0
            or rect.get("right", 9999) > vw + 2
            or rect.get("bottom", 9999) > vh + 2
            or int(dom_info.get("scroll_w", 9999)) > vw + 4
        )
        contrast_info = check_hud_contrast_pixels(arr1, rect)
        scaling_info = measure_room_viewport_coverage(arr1, rect)
        visual_usability_ok = bool(
            contrast_info["hud_contrast_ok"]
            and not clipped_desktop
            and scaling_info["room_scaling_ok"]
        )

        # v4 Check: Responsive compact viewport layout (640x520 — verifies canvas fits & zero horizontal overflow!)
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 640, "height": 520, "deviceScaleFactor": 1, "mobile": False})
        time.sleep(0.15)
        compact_info = _eval_js(
            cdp,
            "(() => {"
            "const c = document.querySelector('canvas');"
            "const r = c ? c.getBoundingClientRect() : null;"
            "return JSON.stringify({rect: r ? {x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height), right: Math.round(r.right), bottom: Math.round(r.bottom)} : null, vw: window.innerWidth, vh: window.innerHeight, scroll_w: document.documentElement.scrollWidth});"
            "})()",
        ) or {}
        crect = compact_info.get("rect") or {}
        cvw, cvh = int(compact_info.get("vw", 640)), int(compact_info.get("vh", 520))
        responsive_layout_ok = bool(
            not clipped_desktop
            and crect
            and crect.get("x", -1) >= 0
            and crect.get("right", 9999) <= cvw + 2
            and crect.get("bottom", 9999) <= cvh + 2
            and int(compact_info.get("scroll_w", 9999)) <= cvw + 4
        )
        # Restore desktop viewport
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 960, "height": 760, "deviceScaleFactor": 1, "mobile": False})
        time.sleep(0.15)

        # Inventory/Progression Integrity at Boot (no unearned blades or pre-collected secrets!)
        st_boot = dom_info.get("qandil_state")
        cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": 400, "y": 300, "button": "left", "clickCount": 1})
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": 400, "y": 300, "button": "left", "clickCount": 1})
        for key, code, vk in (("2", "Digit2", 50), ("3", "Digit3", 51), ("4", "Digit4", 52)):
            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk})
        time.sleep(0.10)
        st_after_keys = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")

        progression_boot_ok = False
        if isinstance(st_boot, dict) and isinstance(st_after_keys, dict):
            s0 = int(st_boot.get("secretsFound", st_boot.get("progressCount", 0)))
            if genre in ("qandil_dungeon", "hybrid_transfer"):
                b0 = st_boot.get("unlockedBlades")
                b1 = st_after_keys.get("unlockedBlades")
                rc = int(st_boot.get("roomsCount", 0))
                room_ok = (expected_start_room is None) or (st_boot.get("room") == expected_start_room)
                progression_boot_ok = bool(room_ok and b0 == ["wind"] and b1 == ["wind"] and s0 == 0 and rc >= 2)
            else:
                progression_boot_ok = bool(s0 == 0 and st_boot.get("room") is not None)

        # Live Movement + Action Responsiveness
        def _run_input_sequence() -> tuple[float, float, Any]:
            ss_a = base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", ""))
            pa = ud / "seq_a.png"
            pa.write_bytes(ss_a)
            aa = np.array(Image.open(pa).convert("RGB"), dtype=np.float32)

            for key, code, vk in (("d", "KeyD", 68), ("ArrowRight", "ArrowRight", 39)):
                cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            time.sleep(0.32)
            for key, code, vk in (("d", "KeyD", 68), ("ArrowRight", "ArrowRight", 39)):
                cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk})
            time.sleep(0.10)
            ss_b = base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", ""))
            pb = ud / "seq_b.png"
            pb.write_bytes(ss_b)
            ab = np.array(Image.open(pb).convert("RGB"), dtype=np.float32)
            mdiff = float(np.mean(np.abs(ab - aa)))

            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": " ", "code": "Space", "windowsVirtualKeyCode": 32})
            time.sleep(0.38)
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

        # v4 Check: Live Return-Door Cooldown & Stable Multi-Room Transition!
        live_return_door_ok = False
        door_details: dict[str, Any] = {}
        if isinstance(world_data, dict) and isinstance(world_data.get("rooms"), list) and len(world_data["rooms"]) >= 2:
            r0 = next((r for r in world_data["rooms"] if r.get("id") == expected_start_room), world_data["rooms"][0])
            exits0 = r0.get("exits") or []
            if exits0:
                t_room = exits0[0].get("targetRoom")
                step_res = _eval_js(
                    cdp,
                    f"(() => {{ try {{ if (typeof window.__qandilTestDoor === 'function') return JSON.stringify(window.__qandilTestDoor({json.dumps(t_room)})); return '\"no_hook\"'; }} catch(e) {{ return JSON.stringify({{err:String(e)}}); }} }})()",
                )
                st_imm = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
                cd_after_enter = int(st_imm.get("exitCooldown", 0)) if isinstance(st_imm, dict) else 0
                # Immediately verify zero bounce-back during 360ms hold
                time.sleep(0.36)
                st_hold = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
                # Now transition back to start room after cooldown expires!
                back_res = _eval_js(
                    cdp,
                    f"(() => {{ try {{ if (typeof window.__qandilTestDoor === 'function') return JSON.stringify(window.__qandilTestDoor({json.dumps(expected_start_room)})); return '\"no_hook\"'; }} catch(e) {{ return 'null'; }} }})()",
                )
                time.sleep(0.28)
                st_back = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
                door_details = {
                    "target_room": t_room,
                    "entered": step_res.get("entered") if isinstance(step_res, dict) else step_res,
                    "cooldown_after_enter": cd_after_enter,
                    "room_after_hold": st_hold.get("room") if isinstance(st_hold, dict) else None,
                    "room_after_return": st_back.get("room") if isinstance(st_back, dict) else None,
                }
                # Strictly require: live hook succeeded, cooldown > 0 immediately upon entry, room held steady (no ping-pong), AND returned cleanly!
                live_return_door_ok = bool(
                    isinstance(step_res, dict)
                    and step_res.get("entered") == t_room
                    and cd_after_enter >= 5
                    and isinstance(st_hold, dict)
                    and st_hold.get("room") == t_room
                    and isinstance(back_res, dict)
                    and isinstance(st_back, dict)
                    and st_back.get("room") == expected_start_room
                )
        else:
            # Non-room genre (e.g., sokoban/dialogue/economy/tactical): check live state-step stability!
            live_return_door_ok = bool(isinstance(st_after_seq1, dict) and st_after_seq1.get("room") is not None)

        # v4 Check: Full Browser-Playable Intermediate Objective + Save/Load Persistence AFTER Intermediate Objective!
        prog_step_res = _eval_js(
            cdp,
            "(() => { try {"
            "  if (typeof window.__qandilProgressStep === 'function') return JSON.stringify(window.__qandilProgressStep());"
            "  return '\"no_prog_hook\"';"
            "} catch(e) { return JSON.stringify({err:String(e)}); } })()",
        )
        # Also move to second room if multi-room dungeon before saving!
        if isinstance(world_data, dict) and isinstance(world_data.get("rooms"), list) and len(world_data["rooms"]) >= 2:
            alt_room = next((r["id"] for r in world_data["rooms"] if r.get("id") != expected_start_room), None)
            if alt_room:
                _eval_js(cdp, f"(() => {{ try {{ if (typeof window.__qandilTestDoor === 'function') window.__qandilTestDoor({json.dumps(alt_room)}); }} catch(e){{}} return 'ok'; }})()")

        st_progressed = _eval_js(cdp, "(() => { try { return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
        if screenshot_dir is not None:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p1, screenshot_dir / "chrome_boot.png")
            shutil.copy2(ud / "seq_b.png", screenshot_dir / "chrome_after_move.png")
            shutil.copy2(ud / "seq_c.png", screenshot_dir / "chrome_after_action.png")
            ss_prog = base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"}).get("result", {}).get("data", ""))
            (screenshot_dir / "chrome_progressed.png").write_bytes(ss_prog)

        prog_before = int(st_boot.get("secretsFound", 0)) + int(st_boot.get("progressCount", 0)) if isinstance(st_boot, dict) else 0
        prog_after = int(st_progressed.get("secretsFound", 0)) + int(st_progressed.get("progressCount", 0)) if isinstance(st_progressed, dict) else 0
        browser_progression_ok = bool(isinstance(st_progressed, dict) and prog_after > prog_before)

        # Save progressed state -> Hard reload -> Load -> Verify BOTH room AND intermediate objective persisted!
        save_load_intermediate_ok = False
        if dom_info.get("has_save_api") and isinstance(st_progressed, dict):
            _eval_js(cdp, "(() => { try { window.__qandilSave(); return 'ok'; } catch(e){ return 'err'; } })()")
            cdp.call("Page.reload", {"ignoreCache": True})
            time.sleep(1.0)
            loaded = _eval_js(cdp, "(() => { try { window.__qandilLoad(); return JSON.stringify(window.__qandilState()); } catch(e){ return 'null'; } })()")
            if isinstance(loaded, dict):
                l_prog = int(loaded.get("secretsFound", 0)) + int(loaded.get("progressCount", 0))
                save_load_intermediate_ok = bool(
                    loaded.get("room") == st_progressed.get("room")
                    and l_prog == prog_after
                    and l_prog > prog_before
                    and loaded.get("unlockedBlades") == st_progressed.get("unlockedBlades")
                )

        # Deterministic Seeded Replay Check
        _eval_js(cdp, "(() => { try { localStorage.clear(); } catch(e) {} return 'ok'; })()")
        cdp.call("Page.reload", {"ignoreCache": True})
        time.sleep(1.0)
        _, _, st_after_seq2 = _run_input_sequence()
        deterministic_ok = bool(
            isinstance(st_after_seq1, dict)
            and isinstance(st_after_seq2, dict)
            and st_after_seq1.get("room") == st_after_seq2.get("room")
            and st_after_seq1.get("secretsFound") == st_after_seq2.get("secretsFound")
            and st_after_seq1.get("seedHash") == st_after_seq2.get("seedHash")
        )

        # rAF cadence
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
        movement_ok = move_diff > 0.04
        action_ok = action_diff > 0.02
        raf_ok = raf_p95 <= 60.0 and len(dts) >= 12
    finally:
        if srv or proc or cdp or ud:
            _close_cdp(srv, proc, cdp, ud)

    # Counterfactual asset provenance check for multi-room worlds
    if genre in ("qandil_dungeon", "hybrid_transfer") and run_counterfactual and data_wired_200 and boot_zero_errors:
        counterfactual_ok = _counterfactual_asset_provenance_check(workspace, browser, st_boot)
    else:
        counterfactual_ok = bool(data_wired_200 and boot_zero_errors)

    checks = {
        "boot_zero_errors": boot_zero_errors,
        "canvas_nonblank_rich": canvas_nonblank,
        "data_wired_200": data_wired_200,
        "asset_provenance_counterfactual": counterfactual_ok,
        "visual_usability_and_room_scaling": visual_usability_ok,
        "responsive_viewport_layout": responsive_layout_ok,
        "progression_boot_integrity": progression_boot_ok,
        "movement_and_action_responsive": bool(movement_ok and action_ok),
        "live_return_door_cooldown": live_return_door_ok,
        "full_browser_progression": browser_progression_ok,
        "save_load_after_intermediate_objective": save_load_intermediate_ok,
        "deterministic_seeded_replay": deterministic_ok,
        "raf_smooth_60fps": raf_ok,
    }
    weights = {
        "boot_zero_errors": 5.0,
        "canvas_nonblank_rich": 3.0,
        "data_wired_200": 3.0,
        "asset_provenance_counterfactual": 4.0,
        "visual_usability_and_room_scaling": 5.0,
        "responsive_viewport_layout": 3.0,
        "progression_boot_integrity": 4.0,
        "movement_and_action_responsive": 3.0,
        "live_return_door_cooldown": 4.0,
        "full_browser_progression": 4.0,
        "save_load_after_intermediate_objective": 4.0,
        "deterministic_seeded_replay": 2.0,
        "raf_smooth_60fps": 1.0,
    }
    score = round(sum(weights[k] for k, v in checks.items() if v), 2)
    return {
        "pass": all(checks.values()),
        "score": score,
        "max_score": 45.0,
        "checks": checks,
        "hud_metrics": contrast_info,
        "room_scaling_metrics": scaling_info,
        "door_cooldown_details": door_details,
        "responsive_compact_rect": crect,
        "movement_pixel_diff": round(move_diff, 4),
        "action_pixel_diff": round(action_diff, 4),
        "raf_p95_ms": round(raf_p95, 2),
        "js_errors": js_errors,
        "http_errors": http_errors,
        "fetched_data_files": sorted(fetched_urls),
    }


def evaluate_workspace_v4(
    workspace: Path,
    *,
    genre: str = "qandil_dungeon",
    screenshot_dir: Path | None = None,
    run_chrome: bool = True,
    run_counterfactual: bool = True,
    game_code_provenance: str = "agent_generated",
) -> dict[str, Any]:
    """Full QANDIL-GYM-04 Strict Evaluator v4 combining:
      - Track A: Live Chrome CDP v4 (45 pts: room scaling, responsive layout, live door cooldown, progression, intermediate save/load, WCAG HUD, counterfactual provenance)
      - Track B: Contract Data Verification (25 pts)
      - Track C: Independent State-Machine Reference Solver (20 pts)
      - Track D: Thematic Cohesion & Anti-Tamper Integrity (10 pts)
    """
    tamper_ok, tamper_issues = _check_anti_tamper_v4(workspace)

    # Track C: Reference solver on data/world_rooms.json
    wp = workspace / "data" / "world_rooms.json"
    if wp.exists():
        wdata = json.loads(wp.read_text(encoding="utf-8"))
        cert = solve_task_world(genre, wdata)
        c_pass = cert.solvable
        c_score = 20.0 if c_pass else round(20.0 * sum(1 for v in cert.invariants_verified.values() if v) / max(1, len(cert.invariants_verified)), 2)
        c_track = {
            "pass": c_pass,
            "score": c_score,
            "max_score": 20.0,
            "invariants_verified": cert.invariants_verified,
            "failures": [k for k, v in cert.invariants_verified.items() if not v],
            "notes": cert.notes,
            "solution_steps": len(cert.action_plan),
        }
    else:
        c_track = {"pass": False, "score": 0.0, "max_score": 20.0, "failures": ["missing_world_rooms_json"]}

    # Track B: Contracts (for qandil_dungeon use full LudoJinn contract suite; for other genres verify valid JSON data files!)
    if genre == "qandil_dungeon":
        b_raw = eval_ludojinn_contracts(workspace)
        b_ratio = float(b_raw["score"]) / max(1.0, float(b_raw["max_score"]))
        b_track = {"pass": bool(b_raw["score"] >= 0.85 * b_raw["max_score"]), "score": round(25.0 * b_ratio, 2), "max_score": 25.0, "raw_v2": b_raw}
    else:
        data_ok = wp.exists() and c_track["pass"]
        b_track = {"pass": data_ok, "score": 25.0 if data_ok else 0.0, "max_score": 25.0}

    # Track D: Cohesion & anti-tamper
    if genre == "qandil_dungeon":
        d_raw = eval_thematic_cohesion(workspace)
        d_ratio = float(d_raw["score"]) / max(1.0, float(d_raw["max_score"]))
        d_score = round(10.0 * d_ratio, 2) if tamper_ok else 0.0
    else:
        d_score = 10.0 if (tamper_ok and (workspace / "index.html").exists() and (workspace / "src" / "engine.js").exists()) else 0.0
    d_track = {"pass": bool(tamper_ok and d_score >= 8.0), "score": d_score, "max_score": 10.0, "anti_tamper_ok": tamper_ok, "tamper_issues": tamper_issues}

    # Track A: Live Chrome CDP v4
    if run_chrome:
        a_track = probe_chrome_v4(workspace, genre=genre, screenshot_dir=screenshot_dir, run_counterfactual=run_counterfactual)
    else:
        a_track = {"pass": False, "score": 0.0, "max_score": 45.0, "skipped": True}

    total = round(a_track["score"] + b_track["score"] + c_track["score"] + d_track["score"], 2)
    all_pass = bool(tamper_ok and a_track["pass"] and b_track["pass"] and c_track["pass"] and d_track["pass"])
    return {
        "evaluator_version": "QANDIL-GYM-04/eval/v4",
        "evaluator_provenance": "human_authored_benchmark_infrastructure",
        "game_code_provenance": game_code_provenance,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "genre": genre,
        "core_v4_100": total,
        "all_v4_tracks_pass": all_pass,
        "tracks": {
            "A_chrome_v4_45": a_track,
            "B_contracts_25": b_track,
            "C_solver_world_20": c_track,
            "D_cohesion_tamper_10": d_track,
        },
    }
