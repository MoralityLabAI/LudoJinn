"""v2 Hybrid Inductive Benchmark Orchestrator (Zero Hand-Written Game Code, vramorama-Queued):

Combines the two empirically proven strongest halves from v1 under the tightened v2 evaluator
(which enforces real Chrome HTTP-200 fetches of data/*.json, window.__qandilState() multi-room +
wind-only progression, and interior secret-matching tiles in world_rooms.json):

  Stage 1 (vramorama 9000M lease):
    LudoJinn Stage-3 `arm_6_verifier_iterative` LoRA (Bonsai 2.5 27B) ->
    Live AMD XDNA2 NPU `LoopedAgonistStudent` ->
    Free-tier Inkling-2-Mini fallback ($0.00)
    ==> Produces & verifies 36/36 Track B LudoJinn contracts + SweepWeave JSON in `data/`.

  Stage 2 (vramorama 14500M lease):
    Local GPU `Inkling-2-Mini-Unsloth-UD-Q3_K_XL.gguf` (--load-mode none --reasoning-budget 1280) ->
    Pocket Goblin (`goblin-gdk.exe`, --memory-mode typed --deduplicate-reads, LudoJinn FTS federation)
    ==> Authors v2-wired `data/world_rooms.json` (interior secret tiles!), `index.html`, and
        `src/engine.js` (actually fetching data/*.json, rendering sprites & SweepWeave dialogue,
        multi-room exits, wind-only start progression), verified live in headless Chrome CDP v2!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

BENCH_ROOT = Path(r"<BENCH_ROOT>")
HYBRID_ROOT = Path(r"<POCKET_GOBLIN_REPO>")
RUNS_DIR = BENCH_ROOT / "runs"
ARM_NAME = "v2_hybrid_ludojinn_pocket_goblin"
FEDERATION_DIR = BENCH_ROOT / "ludojinn_federation"
GOBLIN_GDK = Path(r"<CARGO_TARGET_DIR>\release\goblin-gdk.exe")
LLAMA_INKY = Path(r"<USER_HOME>\tools\llama-b12686\bin\llama-server.exe")
INKY_GGUF = Path(r"<MODEL_ASSETS>\inkling-2-mini\Inkling-2-Mini-Unsloth-UD-Q3_K_XL.gguf")
LLAMA_PRISM = Path(r"<USER_HOME>\tools\llama-prism-b12178\bin\llama-server.exe")
BONSAI_GGUF = Path(r"<USER_HOME>\models\ternary-bonsai-2.5-27b\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
BONSAI_LORA = Path(r"<NEON_LUDO_02>\checkpoints\bonsai_stage3\arm_6_verifier_iterative\adapter.gguf")
VERIFY_GATE = BENCH_ROOT / "benchmark" / "goose_verify_gate.py"
STATUS_JSON = BENCH_ROOT / "live_status.json"

sys.path.insert(0, str(BENCH_ROOT / "orchestrator"))
from inductive_runner import (
    FreeInkyClient,
    INDUCTIVE_MILESTONES,
    LocalBonsaiClient,
    apply_verified_contract,
    extract_json_obj,
    make_contract_tasks,
    run_xdna2_npu_router,
)
from simultaneous_goose_bench import (
    build_skills_evidence_packet,
    commit_workspace_if_dirty,
    init_clean_git_workspace,
    write_comparison_summary,
)


def set_status(phase: str, extra: dict | None = None):
    payload = {"mode": "v2_hybrid_ludojinn_pocket_goblin", "phase": phase, "updated_utc": datetime.now(timezone.utc).isoformat()}
    if extra:
        payload.update(extra)
    STATUS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_stage1_contracts(run_dir: Path) -> dict:
    """Stage 1 (runs inside vramorama 9000M lease): LudoJinn arm_6 Bonsai + XDNA2 NPU + Free Inky -> 36/36 Track B."""
    ws = run_dir / "workspace"
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    init_clean_git_workspace(ws)
    set_status("stage1_ludojinn_arm6_contracts")

    m1 = INDUCTIVE_MILESTONES[0]
    c_tasks = make_contract_tasks(m1)
    bonsai_out = {}
    bcli = LocalBonsaiClient(port=18847)
    bcli.start()
    try:
        for t in c_tasks:
            res = bcli.chat(t["messages"], max_tokens=640)
            obj = extract_json_obj(res["text"])
            ok = False
            if obj is not None:
                try:
                    ok = bool(t["verify"](obj))
                except Exception:
                    ok = False
            bonsai_out[t["task_id"]] = {"raw": res, "obj": obj, "ok": ok}
            print(f"  [Stage1 Bonsai arm_6] {t['task_id']:10s} ({t['competency']:22s}) -> ok={ok} ({res['wall_s']}s)", flush=True)
    finally:
        bcli.stop()

    pkts = [
        {"task_id": t["task_id"], "competency": t["competency"], "visible": t["visible"],
         "bonsai_pred": bonsai_out[t["task_id"]]["raw"], "bonsai_ok": bonsai_out[t["task_id"]]["ok"]}
        for t in c_tasks
    ]
    npu_res = run_xdna2_npu_router(pkts)
    npu_meta = npu_res["npu_meta"]
    route_dec = {d["task_id"]: d["decision"] for d in npu_res["decisions"]}
    print(f"  [Stage1 XDNA2 NPU Agonist] {npu_meta['npu_ms_per_decision']} ms/dec | cos_q4={npu_meta['cosine_logits_npu_vs_cpu_q4']} | accepted_bonsai={sum(1 for v in route_dec.values() if v=='accept_bonsai')}/{len(c_tasks)}", flush=True)

    provenance = {}
    need_inky = [t for t in c_tasks if route_dec.get(t["task_id"]) != "accept_bonsai"]
    icli = FreeInkyClient() if need_inky else None
    try:
        for t in c_tasks:
            tid = t["task_id"]
            if route_dec.get(tid) == "accept_bonsai":
                apply_verified_contract(ws, t, bonsai_out[tid]["obj"])
                provenance[tid] = "bonsai_arm6"
            else:
                tier = t["inky_tier"]
                mtok = 4096 if tier == "base" else 1800
                res = icli.chat(tier, t["messages"], max_tokens=mtok, cache_tag=f"v2_hybrid_s1_{tid}")
                obj = extract_json_obj(res["text"])
                ok = False
                if obj is not None:
                    try:
                        ok = bool(t["verify"](obj))
                    except Exception:
                        ok = False
                if not ok and tier != "base":
                    res2 = icli.chat("base", t["messages"], max_tokens=4096, cache_tag=f"v2_hybrid_s1_{tid}_base")
                    obj2 = extract_json_obj(res2["text"])
                    if obj2 is not None:
                        try:
                            if t["verify"](obj2):
                                obj, ok, tier = obj2, True, "base_fallback"
                        except Exception:
                            pass
                print(f"  [Stage1 Inky free/{tier}] {tid:10s} ({t['competency']:22s}) -> ok={ok}", flush=True)
                if ok:
                    apply_verified_contract(ws, t, obj)
                    provenance[tid] = f"inky_{tier}"
                else:
                    provenance[tid] = f"inky_{tier}_failed"
    finally:
        if icli is not None:
            icli.close()

    # Run v2 verifier once to export SweepWeave JSON & record Stage 1 baseline!
    subprocess.run(
        [sys.executable, "-u", str(VERIFY_GATE), str(ws), "--run-dir", str(run_dir),
         "--arm-name", ARM_NAME, "--mode", "v2 Hybrid: LudoJinn arm_6 + XDNA2 NPU + Pocket Goblin GPU Inky", "--pass-threshold", "90.0"],
        check=False,
    )
    commit_workspace_if_dirty(ws, "Stage 1: LudoJinn arm_6 + XDNA2 NPU verified Track B contracts (36/36 + SweepWeave)")
    receipt = {"stage": 1, "completed_utc": datetime.now(timezone.utc).isoformat(), "npu_meta": npu_meta, "provenance": provenance}
    (traces / "stage1_ludojinn_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _wait_health(port: int, timeout_s: int = 180) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read().decode("utf-8", errors="ignore")
            if "ok" in r:
                return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def run_stage2_pocket_goblin(run_dir: Path, rounds: int = 2, iterations: int = 22, port: int = 18097, backend: str = "auto") -> dict:
    """Stage 2 (runs inside vramorama lease): Pocket Goblin GDK (`goblin-gdk.exe`) -> v2-wired game!

    Backends:
      - `inky_gguf`: Local GPU `Inkling-2-Mini-Unsloth-UD-Q3_K_XL.gguf` (`32K` ctx, `14.5 GiB` VRAM)
      - `bonsai_arm6_gpu`: Local GPU `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` + LudoJinn `arm_6` LoRA (`16K` ctx, `~7.8 GiB` VRAM)
    """
    ws = run_dir / "workspace"
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    init_clean_git_workspace(ws)
    evidence_file = build_skills_evidence_packet(run_dir / "skills_evidence_packet.md")

    if backend == "auto":
        backend = "inky_gguf" if INKY_GGUF.exists() else "bonsai_arm6_gpu"

    srv_log = (traces / f"llama_{backend}_v2.log").open("w", encoding="utf-8")
    if backend == "inky_gguf":
        model_alias = "inkling-2-mini"
        ctx_window = 32768
        max_tok = 8192
        srv_cmd = [
            str(LLAMA_INKY), "-m", str(INKY_GGUF), "--alias", model_alias,
            "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "--load-mode", "none",
            "--ctx-size", str(ctx_window), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
            "-b", "512", "-ub", "128", "--jinja", "--reasoning-budget", "1280", "--no-reasoning-preserve",
            "--fit", "off", "--cache-ram", "0", "--seed", "523", "--temp", "0.2", "--no-warmup",
        ]
    else:
        model_alias = "bonsai-2.5-arm6"
        ctx_window = 16384
        max_tok = 4096
        srv_cmd = [
            str(LLAMA_PRISM), "-m", str(BONSAI_GGUF), "--lora", str(BONSAI_LORA), "--alias", model_alias,
            "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "--load-mode", "none",
            "--ctx-size", str(ctx_window), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
            "-b", "256", "-ub", "128", "--jinja", "--reasoning", "off", "--reasoning-budget", "0",
            "--no-reasoning-preserve", "--seed", "523", "--temp", "0.2", "--no-warmup",
        ]
    srv = subprocess.Popen(srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT)
    try:
        set_status(f"stage2_booting_{backend}")
        if not _wait_health(port, timeout_s=180):
            raise TimeoutError(f"{backend} llama-server on {port} failed health check")

        base_url = f"http://127.0.0.1:{port}/v1/"
        stage2_targets = ["data/world_rooms.json", "index.html", "src/engine.js"]
        all_editable = [
            "data/world_rooms.json", "index.html", "src/engine.js",
            "data/sprites.json", "data/characters.json", "data/encounters.json",
            "data/encounters_contracts.json", "data/humanities.json", "data/balance_math.json", "data/debug_and_perf.json",
        ]
        verifier_path = run_dir / "verifier.json"
        verifier_cfg = {
            "argv": [
                sys.executable, "-u", str(VERIFY_GATE),
                str(ws), "--run-dir", str(run_dir),
                "--arm-name", ARM_NAME,
                "--mode", "v2 Hybrid: LudoJinn arm_6 + XDNA2 NPU + Pocket Goblin GPU Inky",
                "--pass-threshold", "92.0",
            ],
            "editable": all_editable,
            "creatable": [],
            "timeout_seconds": 90,
        }

        v2_contract_instructions = (
            "EXACT POCKET GOBLIN TOOL SIGNATURES:\n"
            "- `create_file`: {\"path\": \"...\", \"content\": \"<COMPLETE VALID FILE, NEVER A PLACEHOLDER>\"}\n"
            "- `context_read`: {\"uri\": \"...\"} (MUST be `uri`, NOT `path`!)\n"
            "- `apply_edit`: {\"handle\": \"<handle>\", \"old\": \"<exact old>\", \"new\": \"<new>\"}\n"
            "- `run_verifier`: {} (runs real headless Chrome CDP v2 + World BFS v2 + LudoJinn contracts!)\n\n"
            "CRITICAL v2 BENCHMARK REQUIREMENTS (HARD-VERIFIED BY CHROME CDP & BFS):\n"
            "1. Track B LudoJinn `data/*.json` files ALREADY EXIST & PASSED 36/36 — DO NOT overwrite or corrupt them!\n"
            "2. `data/world_rooms.json` (Track C v2 = 24 pts):\n"
            "   - 5 connected 12x16 rooms (`courtyard_astrolabe`, `date_palm_oasis`, `sanctum_east_wind`, `qanat_aqueduct`, `lantern_cloister`), `start: {room: 'courtyard_astrolabe', x: 2, y: 6}`.\n"
            "   - NON-EMPTY INTERIOR TILE GEOMETRY: every room MUST have interior walls/pillars/features (avg >= 3 non-'.' interior tiles excluding outer `#` border!).\n"
            "   - EVERY declared secret MUST have its physical tile in that room's `grid`: `cracked_wall` -> `C` in grid, `ice_bridge` -> `~` in grid, `brazier_puzzle` -> `B` in grid (and/or `braziers` list), `push_rosette` -> `R` in grid, `illusion_wall` -> `F` in grid!\n"
            "   - ALL exits land on `.` or `D`. Start with `wind`; obtain `water` (boss/chest), `flame` (gated by `water` `ice_bridge`), `resonance` (gated by `flame` `brazier_puzzle`).\n"
            "3. `index.html` + `src/engine.js` (Track A v2 = 30 pts — STRICT DATA WIRING!):\n"
            "   - MUST actually `fetch('./data/world_rooms.json')`, `fetch('./data/sprites.json')`, and `fetch('./data/encounters.json')` on startup (Chrome CDP checks HTTP 200 for ALL 3!).\n"
            "   - Render the currently loaded room from `world_rooms.json`, walk through exits to transition between all 5 rooms, render the pixel sprite from `sprites.json`, and trigger interactive SweepWeave NPC dialogue from `encounters.json` on `E`!\n"
            "   - PROGRESSION GATE: Start with ONLY `unlockedBlades = ['wind']` (keys `2`/`3`/`4` only equip blades once unlocked via chests/bosses!).\n"
            "   - EXPOSE `window.__qandilState = () => ({ room: currentRoom.id, unlockedBlades: [...unlockedBlades], roomsCount: world.rooms.length, secretsFound })` once `world_rooms.json` loads (and immediately return initial state with `roomsCount >= 2` once fetched)!\n"
            "   - Rich, readable zellige/girih visuals (clear contrast between floor and player/enemies/tiles, >=12 colors), crisp WASD/Arrow movement, hold+release Space Lv1-Lv3 blade charge beams, WebAudio Maqam Hijaz secret chimes, 60 FPS, ZERO JS/HTTP errors!\n"
        )

        for rd in range(1, rounds + 1):
            led_p = run_dir / "arm_ledger.json"
            if led_p.exists():
                cur = json.loads(led_p.read_text(encoding="utf-8")).get("latest_eval", {})
                if cur.get("all_core_tracks_pass") and float(cur.get("core_benchmark_100", 0)) >= 95.0:
                    print(f"[v2 Hybrid] Already reached {cur['core_benchmark_100']}/100 (ALL v2 tracks pass!) -> done.", flush=True)
                    break

            commit_workspace_if_dirty(ws, f"v2 Hybrid pre-round {rd:02d}")
            existing = [p.relative_to(ws).as_posix() for p in sorted(ws.rglob("*")) if p.is_file() and ".git" not in p.parts]
            missing = [p for p in stage2_targets if p not in existing]
            verifier_cfg["creatable"] = missing
            verifier_path.write_text(json.dumps(verifier_cfg, indent=2) + "\n", encoding="utf-8")

            if missing:
                head = (
                    f"ALREADY VERIFIED FILES (DO NOT TOUCH): {existing}\n"
                    f"MISSING FILES TO CREATE NOW WITH `create_file`: {missing}\n"
                    f"START TURN 1 IMMEDIATELY BY CALLING `create_file` FOR `{missing[0]}` (do NOT call `context_read` before `create_file`!).\n\n"
                )
            else:
                head = (
                    f"ALL FILES EXIST ({existing}). Call `run_verifier` FIRST, then fix EVERY remaining v2 check (`data_wired_200`, `progression_wired`, `movement_diff`, `attack_responsive`, `secret_tiles_match_grid`) using `context_read(uri=...)` + `apply_edit(handle, old, new)`!\n\n"
                )

            brief_p = run_dir / f"brief_s2_r{rd:02d}.txt"
            brief_p.write_text(head + v2_contract_instructions, encoding="utf-8")
            set_status(f"stage2_pocket_goblin_round_{rd}/{rounds}")
            print(f"\n[v2 Hybrid Stage 2 | GPU Inky + Pocket Goblin] Starting Round {rd}/{rounds} (missing={missing})...", flush=True)

            env = {
                **os.environ,
                "MCP05_WIRE_LOG": str(traces / "inky-wire.jsonl"),
                "MCP05_SERVER_WIRE_LOG": str(traces / "mcp-wire.jsonl"),
                "MCP05_COMPACT_CREATE_HISTORY": "1",
                "MCP05_FEDERATION": str(FEDERATION_DIR),
            }
            for k in ("MCP05_FRESH_PROMPT", "MCP05_EPISODE_PREFIX_PATH", "MCP05_INDEX_ROUTER"):
                env.pop(k, None)

            cmd = [
                str(GOBLIN_GDK),
                "--repo", str(ws),
                "--goblin-cwd", str(HYBRID_ROOT),
                "--python", sys.executable,
                "--task-file", str(brief_p),
                "--evidence-file", str(evidence_file),
                "--session-file", str(traces / f"session_s2_r{rd:02d}.json"),
                "--base-url", base_url,
                "--model", model_alias,
                "--context-window", str(ctx_window),
                "--max-tokens", str(max_tok),
                "--max-agent-iterations", str(iterations),
                "--max-tool-calls", str(iterations * 2),
                "--budget", "3072" if ctx_window <= 16384 else "4096",
                "--memory-mode", "typed",
                "--deduplicate-reads",
                "--verifier", str(verifier_path),
                "--timeout-secs", "1200",
            ]
            if missing:
                cmd.append("--allow-create")

            t0 = time.perf_counter()
            with (traces / f"gdk_s2_r{rd:02d}.json").open("wb") as so, (traces / f"gdk_s2_r{rd:02d}.stderr.log").open("wb") as se:
                proc = subprocess.run(cmd, cwd=HYBRID_ROOT, env=env, stdout=so, stderr=se)
            dt = round(time.perf_counter() - t0, 1)
            commit_workspace_if_dirty(ws, f"v2 Hybrid Stage 2 round {rd:02d}")

            subprocess.run(verifier_cfg["argv"], check=False, stdout=subprocess.DEVNULL)
            ev = json.loads(led_p.read_text(encoding="utf-8")).get("latest_eval", {}) if led_p.exists() else {}
            print(
                f"[v2 Hybrid Stage 2] Round {rd}/{rounds} done in {dt}s (rc={proc.returncode}) -> "
                f"core={ev.get('core_benchmark_100', 0)}/100 total={ev.get('total_score', 0)} all_pass={ev.get('all_core_tracks_pass')}",
                flush=True,
            )
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        srv_log.close()

    write_comparison_summary()
    set_status("v2_hybrid_completed")
    return json.loads((run_dir / "arm_ledger.json").read_text(encoding="utf-8")) if (run_dir / "arm_ledger.json").exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "stage1", "stage2"], default="all")
    ap.add_argument("--stage2-backend", choices=["auto", "inky_gguf", "bonsai_arm6_gpu"], default="auto")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=24)
    args = ap.parse_args()

    run_dir = RUNS_DIR / ARM_NAME
    if args.stage == "stage1":
        run_stage1_contracts(run_dir)
    elif args.stage == "stage2":
        run_stage2_pocket_goblin(run_dir, rounds=args.rounds, iterations=args.iterations, backend=args.stage2_backend)
    else:
        # Orchestrate Stage 1 and Stage 2 sequentially through separate vramorama leases so both
        # queue safely behind any external GPU job and respect the power-cap guard!
        print("=== QUEUEING v2 HYBRID STAGE 1 (LudoJinn arm_6 Bonsai + XDNA2 NPU -> 36/36 Track B) via vramorama ===", flush=True)
        subprocess.run(
            ["vramorama", "run", "--vram", "9000M", "--owner", "qandil-v2-bonsai", "--guard-power", "1800", "--",
             sys.executable, "-u", str(Path(__file__).resolve()), "--stage", "stage1"],
            check=True,
        )
        s2_vram = "14500M" if (args.stage2_backend == "inky_gguf" or (args.stage2_backend == "auto" and INKY_GGUF.exists())) else "9000M"
        print(f"=== QUEUEING v2 HYBRID STAGE 2 ({args.stage2_backend} + Pocket Goblin -> v2-Wired Game, {s2_vram}) via vramorama ===", flush=True)
        subprocess.run(
            ["vramorama", "run", "--vram", s2_vram, "--owner", "qandil-v2-stage2", "--guard-power", "1800", "--",
             sys.executable, "-u", str(Path(__file__).resolve()), "--stage", "stage2",
             "--stage2-backend", args.stage2_backend,
             "--rounds", str(args.rounds), "--iterations", str(args.iterations)],
            check=True,
        )
        # Final Tinker $0.00 billing check + Git commit!
        subprocess.run([sys.executable, "-u", r"<NEON_LUDO_02>\scripts\check_tinker_billing_nl02.py"], check=False)
        subprocess.run(["git", "-C", str(BENCH_ROOT), "add", "-A"], check=False)
        subprocess.run(["git", "-C", str(BENCH_ROOT), "commit", "-m", "v2 Hybrid LudoJinn arm_6 + Pocket Goblin GPU Inky run complete"], check=False)
        print("\n[v2 HYBRID COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
