"""CPU-only unit, contract, parity, DataGoblin handoff, and scrub tests for GamesBench federation."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

FED_DIR = Path(__file__).resolve().parents[1]
if str(FED_DIR) not in sys.path:
    sys.path.insert(0, str(FED_DIR))

from gamesbench_fed.splits import HANOI_SPLITS, SOKOBAN_SPLITS, assert_splits_disjoint  # noqa: E402


def test_splits_strictly_disjoint_and_seal_matches():
    info = assert_splits_disjoint()
    assert info["disjoint_verified"] is True
    assert info["counts"]["hanoi"] == {"train": 8, "dev": 4, "confirm": 4}
    assert info["counts"]["sokoban"] == {"train": 24, "dev": 10, "confirm": 10}
    seal_p = FED_DIR / "receipts" / "federation_seal.json"
    if seal_p.is_file():
        seal = json.loads(seal_p.read_text(encoding="utf-8"))
        assert seal["confirm_seal_sha256"] == info["confirm_seal_sha256"]
        assert seal["confirm_solutions_in_repo"] is False


def test_provenance_receipts_and_datagoblin_handoff_integrity():
    prov_p = FED_DIR / "provenance.json"
    assert prov_p.is_file()
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    assert prov["upstream"]["license"] == "MIT"
    assert prov["upstream"]["repo"] == "https://github.com/lmmontoya-ai/GamesBench"
    assert prov["user_fork"]["repo"] == "https://github.com/patrickdugan/GamesBench"

    for name in (
        "federation_seal.json",
        "vision_replay_parity.json",
        "baseline_scorecard.json",
        "upstream_solvability_audit.json",
    ):
        assert (FED_DIR / "receipts" / name).is_file(), f"Missing receipt {name}"

    audit = json.loads((FED_DIR / "receipts" / "upstream_solvability_audit.json").read_text(encoding="utf-8"))
    assert audit["total_bundled_levels"] == 11
    assert audit["unsolvable_level_ids"] == [
        "starter-authored-v2:4",
        "starter-authored-v2:6",
        "starter-authored-v2:7",
        "starter-authored-v2:8",
    ]
    assert audit["fixed_detector_exact_match_on_all_11"] is True

    parity = json.loads((FED_DIR / "receipts" / "vision_replay_parity.json").read_text(encoding="utf-8"))
    assert parity["all_checks_passed"] is True
    for chk in parity["checks"]:
        assert (FED_DIR / "receipts" / chk["showcase_png"]).is_file()
        assert chk["tampered_solved_claim_rejected"] is True

    sc = json.loads((FED_DIR / "receipts" / "baseline_scorecard.json").read_text(encoding="utf-8"))
    assert sc["paid_api_calls"] == 0
    for sp in ("train", "dev", "confirm"):
        assert sc["hanoi"][sp]["optimal_solver"]["solve_rate"] == 1.0
        assert sc["hanoi"][sp]["optimal_solver"]["all_replay_verified"] is True
        assert sc["sokoban"][sp]["optimal_solver"]["solve_rate"] == 1.0
        assert sc["sokoban"][sp]["optimal_solver"]["all_replay_verified"] is True

    dg_manifest_p = FED_DIR / "datagoblin_export" / "data_corpus_handoff.json"
    assert dg_manifest_p.is_file()
    dg = json.loads(dg_manifest_p.read_text(encoding="utf-8"))
    assert dg["schema"] == "DataCorpusHandoff/v1"
    assert dg["provenance"]["paid_api_calls"] == 0
    assert dg["split_isolation_audit"]["audit_passed"] is True
    assert dg["split_isolation_audit"]["dev_overlap"] == 0
    assert dg["split_isolation_audit"]["confirm_overlap"] == 0

    shard = dg["shards"][0]
    shard_p = FED_DIR / "datagoblin_export" / shard["filename"]
    assert shard_p.is_file()
    assert sha256(shard_p.read_bytes()).hexdigest() == shard["sha256"]

    eval_ids = {
        item["task_id"]
        for sp in ("dev", "confirm")
        for item in (HANOI_SPLITS[sp] + SOKOBAN_SPLITS[sp])
    }
    rows = [json.loads(ln) for ln in shard_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == shard["records"]
    for row in rows:
        assert row["split"] == "train_only"
        assert row["task_id"] not in eval_ids
        assert row["replay_verified"] is True


def test_native_gamesbench_adapter_solvers_vision_and_replay():
    pytest.importorskip("games_bench")
    from gamesbench_fed.adapter import build_multimodal_observation, instantiate_task, replay_verify_episode
    from gamesbench_fed.solvers import solve_hanoi_optimal, solve_sokoban_bfs

    # 1. Exact 4-peg Frame-Stewart optimal solver matches GamesBench optimal_steps()
    h_spec = HANOI_SPLITS["train"][6]  # 4 pegs, 5 disks
    hb = instantiate_task("hanoi", h_spec, split="train")
    moves = solve_hanoi_optimal(h_spec["n_disks"], h_spec["n_pegs"], goal_peg=h_spec["goal_peg"])
    assert len(moves) == hb.env.optimal_steps()
    ver = replay_verify_episode("hanoi", h_spec, moves, claimed_solved=True, claimed_move_count=len(moves))
    assert ver["replay_verified"] is True
    assert ver["actual_solved"] is True

    # 2. Sokoban BFS solver solves bundled starter-authored-v1:2 optimally and passes vision parity
    s_spec = SOKOBAN_SPLITS["dev"][1]
    sb = instantiate_task("sokoban", s_spec, split="dev")
    obs0 = build_multimodal_observation(sb, include_image=True)
    assert obs0["spatial_6x6x12_fp16"].shape == (6, 6, 12)
    sol = solve_sokoban_bfs(sb.env.level)
    assert sol is not None and len(sol) == sb.env.level.optimal_moves
    sver = replay_verify_episode("sokoban", s_spec, sol, claimed_solved=True, claimed_move_count=len(sol))
    assert sver["replay_verified"] is True

    # 3. End-to-end OpenAICompatibleProvider loopback test driving SokobanGameAdapter through run_tool_calling_episode
    import http.server
    import threading
    from games_bench.llm import OpenAICompatibleProvider, run_tool_calling_episode

    move_iter = iter(sol)

    class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            direction = next(move_iter, "right")
            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "sokoban_move",
                                        "arguments": json.dumps({"direction": direction}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sb_live = instantiate_task("sokoban", s_spec, split="dev")
        prov = OpenAICompatibleProvider(model="loopback-test", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0)
        ep = run_tool_calling_episode(sb_live.adapter, prov, max_turns=6, allowed_tools=["sokoban_move"])
        assert ep.solved is True
        assert ep.move_count == len(sol)
        assert ep.illegal_moves == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_federation_scrub_zero_local_paths_or_credentials():
    forbidden = ("C:\\Users\\", "C:/Users/", "ghp_", "hf_")
    for p in FED_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.name == "test_gamesbench_federation.py":
            continue
        if p.suffix in (".py", ".md", ".json", ".jsonl", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in forbidden:
                assert bad not in txt, f"Forbidden string {bad!r} in {p.relative_to(FED_DIR)}"
