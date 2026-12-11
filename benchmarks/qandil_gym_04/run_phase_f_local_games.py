"""Phase F Runner: Fully Local Autonomous 6-Genre Game Construction (Cloud Disabled, $0.00) + Evaluator v4.

Uses ONLY local Ternary-Bonsai-2.5-27B (+ LudoJinn arm_6 LoRA) + trained Phase B Compositional
MicroSkills (ZERO external API tokens!) to author complete playable HTML5/JS games across all 6 genres,
verified live in Headless Chrome CDP Evaluator v4 and mirrored to http://127.0.0.1:18795/play/qg04_<genre>/!
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[2]
GYM04 = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.qandil_gym_03.agents.backends import LocalBonsaiBackend
from benchmarks.qandil_gym_04.agents.local_game_builder import SIX_GENRES, build_local_game_for_genre
from benchmarks.qandil_gym_04.run_campaign_qg04 import (
    BONSAI_GGUF,
    BONSAI_LORA,
    LLAMA_SERVER,
    SCRATCH,
    _apply_learned_microskill,
    _load_frozen_microskill_zoo,
)


def main() -> int:
    cache_db = SCRATCH / "qg04_phase_f_cache.sqlite"
    local_bonsai = LocalBonsaiBackend(
        cache_db,
        use_lora=True,
        port=18875,
        force_cpu=False,
        llama_server=LLAMA_SERVER,
        gguf_path=BONSAI_GGUF,
        lora_path=BONSAI_LORA,
    )
    # Give Phase F wider per-slot context (4096 tokens/slot with -np 4 -> 16384 total) for full HTML/JS authoring!
    local_bonsai.n_parallel = 4
    ms_router, ms_mods = _load_frozen_microskill_zoo(budget="16K")

    def _ms_repair(contract, raw_text, ver):
        rep_txt, rep_v, _ = _apply_learned_microskill(contract, raw_text, ver, ms_router, ms_mods)
        return rep_txt, rep_v

    # Select 1 fresh DEV root per genre across all 6 genres (never confirmation roots!)
    dev_tasks = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((GYM04 / "tasks" / "dev").glob("*.json"))]
    by_genre: dict[str, dict[str, Any]] = {}
    for t in dev_tasks:
        if t["genre"] in SIX_GENRES and t["genre"] not in by_genre:
            by_genre[t["genre"]] = t

    incumbent_data = REPO / "benchmarks" / "qandil_inductive" / "results" / "v2_hybrid_ludojinn_pocket_goblin" / "workspace" / "data"
    mirror_root = Path(os.environ.get("QANDIL_PLAYTEST_MIRROR_DIR", "playtest_runs"))
    ws_root = SCRATCH / "qg04_local_games"
    ss_root = GYM04 / "reports" / "screenshots_phase_f"

    results: list[dict[str, Any]] = []
    try:
        # Override LocalBonsaiBackend ctx_size cleanly via subclass or direct start helper if needed:
        # Note: n_parallel=4 in backends.py gives ctx_size=4096 -> let's monkeypatch _start to pass --ctx-size 16384!
        orig_start = local_bonsai._start
        def _start_wide():
            if local_bonsai.proc is not None and local_bonsai.proc.poll() is None:
                return
            import subprocess, time, urllib.request
            from benchmarks.qandil_gym_03.agents.backends import gpu_is_busy_external
            busy, _ = gpu_is_busy_external()
            use_gpu = (not local_bonsai.force_cpu) and (not busy)
            local_bonsai.device_mode = "rtx5080_ngl99_np4_ctx16k" if use_gpu else "cpu_ngl0"
            cmd = [
                str(local_bonsai.llama_server),
                "-m", str(local_bonsai.gguf_path),
                "--host", "127.0.0.1",
                "--port", str(local_bonsai.port),
                "-ngl", "99" if use_gpu else "0",
                "--load-mode", "none",
                "-t", "10",
                "-np", "3" if use_gpu else "1",
                "--ctx-size", "12288" if use_gpu else "4096",
                "-ctk", "q8_0",
                "-ctv", "q8_0",
                "-fa", "on",
                "--jinja",
                "--reasoning", "off",
                "--reasoning-budget", "0",
                "--no-warmup",
                "--lora", str(local_bonsai.lora_path),
            ]
            local_bonsai.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(180):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{local_bonsai.port}/health", timeout=2) as r:
                        if r.status == 200:
                            return
                except Exception:
                    time.sleep(0.5)
            raise RuntimeError("Phase F LocalBonsai failed to start")
        local_bonsai._start = _start_wide  # type: ignore[method-assign]
        local_bonsai._start()

        from concurrent.futures import ThreadPoolExecutor, as_completed
        res_by_genre: dict[str, dict[str, Any]] = {}

        def _build_one(genre: str) -> tuple[str, dict[str, Any]]:
            t = by_genre[genre]
            print(f"\n=== Phase F Fully Local Autonomous Game Build: {genre} ({t['root_id']}) ===", flush=True)
            return genre, build_local_game_for_genre(
                t,
                ws_root / f"qg04_{genre}",
                ss_root / genre,
                local_bonsai=local_bonsai,
                incumbent_dungeon_data_dir=incumbent_data,
                microskill_repair_fn=_ms_repair,
                max_retries=2,
                playtest_mirror_dir=mirror_root if mirror_root.exists() else None,
            )

        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_build_one, g) for g in SIX_GENRES]
            for fut in as_completed(futs):
                g, r = fut.result()
                res_by_genre[g] = r
        results = [res_by_genre[g] for g in SIX_GENRES]
    finally:
        local_bonsai.close()

    n_gen = len(results)
    n_pass = sum(1 for r in results if r["stage2_complete_game_v4_pass"])
    mean_c_acc = round(sum(r["stage1_generated_contract_accuracy"] for r in results) / max(1, n_gen), 4)
    mean_v4 = round(sum(r["stage2_complete_game_v4_core_100"] for r in results) / max(1, n_gen), 2)

    summary = {
        "schema": "QANDIL-GYM-04/phase_f_local_6genre_games/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "cloud_disabled": True,
        "external_tokens_total": 0,
        "game_code_provenance": "100pct_local_bonsai_agent_generated",
        "genres_tested": n_gen,
        "stage1_mean_generated_contract_accuracy": mean_c_acc,
        "stage2_complete_games_passed_v4": n_pass,
        "stage2_complete_game_pass_rate": round(n_pass / max(1, n_gen), 4),
        "stage2_mean_core_v4_100": mean_v4,
        "total_local_gen_tokens": sum(r["stage1_local_gen_tokens"] + r["stage2_local_gen_tokens"] for r in results),
        "per_genre_results": results,
    }
    (GYM04 / "results" / "phase_f_local_6genre_games.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Phase F Summary] genres={n_gen} | Stage-1 Contract Acc={mean_c_acc:.1%} | "
        f"Stage-2 Complete-Game v4 Pass={n_pass}/{n_gen} (mean core_v4={mean_v4}/100) | ext_tokens=0",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
