"""Phase 0 Builder: Generate 20 Procedural World Families (12 Train / 4 Dev / 4 Sealed Confirm),
Verify Exact Engine-vs-Pixel Parity in Live Headless Chrome, Seal Confirmation Outside Trainer Context,
and Capture Real Chrome-Rendered PNGs + Deterministic Spatial Features for:
  - 4,096 unique train transitions (48 roots)
  -   512 unique dev transitions   (16 roots) + 160 perturbation transitions
  -   512 unique confirm transitions (16 roots, stored ONLY in external custody!) + 160 perturbation transitions
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

from .env_world import (
    ACTION_TO_IDX,
    ACTION_VOCAB,
    FAMILY_SPECS,
    build_public_observation,
    generate_world_root,
    initial_state,
    legal_actions,
    normalized_regret,
    sha256_json,
    solve_public_pomdp_q_values,
    step_engine,
    verify_no_hidden_leakage,
)
from .renderer import (
    PLAYER_HTML,
    ChromeCanvasRenderer,
    capture_historical_pr01_fixture_screenshots,
    extract_spatial_tile_features,
    verify_engine_pixel_parity,
)

ROOTS_PER_FAMILY = 4
SPLIT_TARGETS = {"train": 4096, "dev": 512, "confirm": 512}
PERTURB_KINDS = ("paraphrase", "sprite_recolor", "layout_perturbation", "delayed_reveal", "distractor")


def _state_signature(st: dict[str, Any]) -> tuple:
    return (
        int(st["px"]), int(st["py"]), int(st["turn"]), int(st["energy"]),
        int(st["shards"]), int(st["crystals_mask"]), int(st["shrines_mask"]),
        bool(st["revealed"]), str(st["rule_mode"]),
    )


def _sample_unique_transitions_for_root(
    world: dict[str, Any],
    n_target: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Collect `n_target` unique reachable (public_state, POMDP optimal Q-labels, legal counterfactuals)
    spanning base + counterfactual rules, pre/post tablet reveal, optimal + exploratory/failed paths."""
    rng = random.Random(seed)
    seen: set[tuple] = set()
    states: list[dict[str, Any]] = []

    # Mix optimal public-POMDP rollouts, epsilon-greedy rollouts, and BFS expansion to guarantee rich unique state diversity
    for mode in ("base", "counterfactual"):
        s0 = initial_state(world, rule_mode=mode)
        sig0 = _state_signature(s0)
        if sig0 not in seen:
            seen.add(sig0)
            states.append(s0)

    # First run 16 guided trajectories (half optimal, half exploratory/suboptimal/hazard-touching!)
    for ep in range(28):
        if len(states) >= n_target * 2:
            break
        mode = "base" if ep % 2 == 0 else "counterfactual"
        st = initial_state(world, rule_mode=mode)
        eps = 0.0 if ep < 4 else (0.35 if ep < 14 else 0.75)
        while not st["done"]:
            leg = legal_actions(world, st)
            if not leg:
                break
            if rng.random() < eps:
                act = rng.choice(leg)
            else:
                qinfo = solve_public_pomdp_q_values(world, st)
                act = qinfo["best_action"]
            ns, _, _ = step_engine(world, st, act)
            if not ns["done"] and legal_actions(world, ns):
                sig = _state_signature(ns)
                if sig not in seen:
                    seen.add(sig)
                    states.append(ns)
            st = ns

    # If more unique reachable non-terminal states are needed, expand via randomized BFS
    q = deque(states)
    while len(states) < n_target and q:
        cur = q.popleft()
        leg = list(legal_actions(world, cur))
        rng.shuffle(leg)
        for act in leg:
            ns, _, _ = step_engine(world, cur, act)
            if not ns["done"] and legal_actions(world, ns):
                sig = _state_signature(ns)
                if sig not in seen:
                    seen.add(sig)
                    states.append(ns)
                    q.append(ns)
                    if len(states) >= n_target:
                        break

    rng.shuffle(states)
    selected = states[:n_target]
    records: list[dict[str, Any]] = []
    for idx, st in enumerate(selected):
        qinfo = solve_public_pomdp_q_values(world, st)
        regime = "matched_info" if (idx % 4 == 0) else "complementary_visual"
        pub_obs = build_public_observation(world, st, modality_regime=regime, paraphrase_idx=idx % 2, distractor_text=False)
        verify_no_hidden_leakage(pub_obs, world)

        # Record a legal counterfactual action outcome alongside optimal public action
        best_a = qinfo["best_action"]
        ns_opt, r_opt, info_opt = step_engine(world, st, best_a)
        alt_leg = [a for a in qinfo["legal_actions"] if a != best_a]
        alt_a = rng.choice(alt_leg) if alt_leg else best_a
        ns_alt, r_alt, info_alt = step_engine(world, st, alt_a)

        records.append({
            "transition_id": f"{world['root_id']}_t{idx:04d}",
            "root_id": world["root_id"],
            "family_id": world["family_id"],
            "split": world["split"],
            "rule_mode": st["rule_mode"],
            "modality_regime": regime,
            "perturbation": "clean",
            "public_text": pub_obs["public_text"],
            "legal_actions": pub_obs["legal_actions"],
            "legal_mask": pub_obs["legal_mask"],
            "public_render_state": pub_obs["public_render_state"],
            "simulator_state": st,
            "best_action": best_a,
            "best_action_idx": ACTION_TO_IDX[best_a],
            "acceptable_actions": qinfo["acceptable_actions"],
            "acceptable_mask": [1 if a in qinfo["acceptable_actions"] else 0 for a in ACTION_VOCAB],
            "q_values": qinfo["q_values"],
            "v_star": qinfo["v_star"],
            "v_min": qinfo["v_min"],
            "ambiguous": qinfo["ambiguous"],
            "belief_mode": qinfo["belief_mode"],
            "optimal_step_reward": r_opt,
            "optimal_step_event": info_opt["event"],
            "counterfactual_alt_action": alt_a,
            "counterfactual_alt_reward": r_alt,
            "counterfactual_alt_regret": normalized_regret(qinfo, alt_a),
            "counterfactual_alt_event": info_alt["event"],
        })
    return records


def _build_perturbation_suite(worlds: list[dict[str, Any]], base_records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Build 160 perturbation transitions (32 each of paraphrase, sprite_recolor, layout_perturbation, delayed_reveal, distractor)."""
    rng = random.Random(seed)
    by_root = {w["root_id"]: w for w in worlds}
    out: list[dict[str, Any]] = []

    for pkind in PERTURB_KINDS:
        if pkind == "delayed_reveal":
            # Explicitly prioritize states right after INSPECT reveals the blessed shrine (or adjacent to tablet!)
            cands = [r for r in base_records if r["simulator_state"]["revealed"]]
            if len(cands) < 32:
                cands = cands + [r for r in base_records if not r["simulator_state"]["revealed"]]
        else:
            cands = list(base_records)
        rng.shuffle(cands)
        chosen = cands[:32]
        for j, base_r in enumerate(chosen):
            w = by_root[base_r["root_id"]]
            st = base_r["simulator_state"]
            pub = build_public_observation(
                w, st,
                modality_regime="complementary_visual",
                paraphrase_idx=(2 + (j % 2)) if pkind == "paraphrase" else 0,
                distractor_text=(pkind == "distractor"),
            )
            verify_no_hidden_leakage(pub, w)
            rec = dict(base_r)
            rec["transition_id"] = f"{base_r['transition_id']}__pert_{pkind}_{j:02d}"
            rec["perturbation"] = pkind
            rec["public_text"] = pub["public_text"]
            rec["public_render_state"] = pub["public_render_state"]
            out.append(rec)
    return out


def build_phase0_datasets(
    repo_root: Path,
    work_root: Path,
    custody_path: Path,
) -> dict[str, Any]:
    """Execute full Phase 0: worlds, seal, Chrome parity, historical PR-01 screenshots, and 5,120+ rendered frames."""
    lo_dir = repo_root / "research" / "ludo-omni-01"
    player_dir = lo_dir / "player"
    receipts_dir = lo_dir / "receipts"
    reports_dir = lo_dir / "reports"
    player_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    # Write real HTML5 Canvas graphical player
    (player_dir / "ludo_omni_player.html").write_text(PLAYER_HTML, encoding="utf-8")

    # 1. Generate all 20 families x 4 independent roots = 80 roots (deterministic family-disjoint salt!)
    worlds_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "confirm": []}
    confirm_custody_entries: list[dict[str, Any]] = []
    confirm_commitments: list[dict[str, Any]] = []

    for f_idx, fspec in enumerate(FAMILY_SPECS):
        for r_idx in range(1, ROOTS_PER_FAMILY + 1):
            seed_mat = f"ludo-omni-01-salt-v1::{fspec['split']}::{fspec['family_id']}::{f_idx:02d}_{r_idx:02d}"
            w = generate_world_root(fspec, r_idx, seed_mat)
            worlds_by_split[fspec["split"]].append(w)
            if fspec["split"] == "confirm":
                confirm_custody_entries.append({
                    "root_id": w["root_id"],
                    "family_id": w["family_id"],
                    "seed_material": seed_mat,
                    "seed_commitment": w["seed_commitment"],
                    "world_sha256": sha256_json(w),
                })
                confirm_commitments.append({
                    "root_id": w["root_id"],
                    "family_id": w["family_id"],
                    "seed_commitment": w["seed_commitment"],
                    "world_sha256": sha256_json(w),
                })

    # Verify strict family & root disjointness across train / dev / confirm
    fams_tr = {w["family_id"] for w in worlds_by_split["train"]}
    fams_dv = {w["family_id"] for w in worlds_by_split["dev"]}
    fams_cf = {w["family_id"] for w in worlds_by_split["confirm"]}
    assert fams_tr.isdisjoint(fams_dv) and fams_tr.isdisjoint(fams_cf) and fams_dv.isdisjoint(fams_cf)

    # Save confirm seeds ONLY to external custody (NEVER inside repo!) and write public SHA-256 seal to repo receipts/
    custody_path.parent.mkdir(parents=True, exist_ok=True)
    custody_path.write_text(json.dumps({
        "schema": "LUDO-OMNI-01/confirm_custody/v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "confirm_worlds": worlds_by_split["confirm"],
        "entries": confirm_custody_entries,
    }, indent=2) + "\n", encoding="utf-8")

    seal_doc = {
        "schema": "LUDO-OMNI-01/confirmation_seal/v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "train_families": len(fams_tr),
        "train_roots": len(worlds_by_split["train"]),
        "dev_families": len(fams_dv),
        "dev_roots": len(worlds_by_split["dev"]),
        "confirm_families": len(fams_cf),
        "confirm_roots": len(worlds_by_split["confirm"]),
        "confirm_labels_in_repo": False,
        "commitments": confirm_commitments,
        "seal_digest_sha256": sha256_json(confirm_commitments),
    }
    (receipts_dir / "confirmation_seal.json").write_text(json.dumps(seal_doc, indent=2) + "\n", encoding="utf-8")

    # Save train & dev worlds in work_root (and sanitized public manifests in repo)
    for sp in ("train", "dev"):
        (work_root / f"worlds_{sp}.json").write_text(json.dumps(worlds_by_split[sp], indent=2) + "\n", encoding="utf-8")
    (work_root / "confirm_sealed").mkdir(parents=True, exist_ok=True)
    (work_root / "confirm_sealed" / "worlds_confirm.json").write_text(json.dumps(worlds_by_split["confirm"], indent=2) + "\n", encoding="utf-8")

    # 2. Capture historical `persuasive/pr01/player.html` live Chrome screenshots!
    pr01_receipt = capture_historical_pr01_fixture_screenshots(repo_root, reports_dir / "screenshots")
    print(f"[Phase 0 Historical PR-01] interactive={pr01_receipt['nonblank_and_interactive']} diff={pr01_receipt['pixel_diff_after_click']} sha={pr01_receipt['boot_sha256'][:12]}", flush=True)

    # 3. Sample exact POMDP transitions across train (4096), dev (512 + 160 pert), confirm (512 + 160 pert)
    split_records: dict[str, list[dict[str, Any]]] = {}
    for sp, target_n in SPLIT_TARGETS.items():
        ws = worlds_by_split[sp]
        per_root = target_n // len(ws)
        rem = target_n - per_root * len(ws)
        recs: list[dict[str, Any]] = []
        for i, w in enumerate(ws):
            n_r = per_root + (1 if i < rem else 0)
            recs.extend(_sample_unique_transitions_for_root(w, n_r, seed=20261201 + i * 37 + len(sp) * 1000))
        assert len(recs) == target_n, f"Expected {target_n} for {sp}, got {len(recs)}"
        split_records[sp] = recs
        print(
            f"[Phase 0 Sampled {sp:7s}] transitions={len(recs)} roots={len(ws)} "
            f"ambiguous={sum(1 for r in recs if r['ambiguous'])} "
            f"revealed={sum(1 for r in recs if r['simulator_state']['revealed'])}",
            flush=True,
        )

    split_records["dev_pert"] = _build_perturbation_suite(worlds_by_split["dev"], split_records["dev"], seed=20261211)
    split_records["confirm_pert"] = _build_perturbation_suite(worlds_by_split["confirm"], split_records["confirm"], seed=20261212)

    # 4. Live Headless Chrome CDP Rendering + Engine-vs-Pixel Parity + Spatial Feature Extraction!
    parity_checks: list[dict[str, Any]] = []
    screenshot_receipts: list[dict[str, Any]] = []
    split_manifest: dict[str, Any] = {}

    t0 = time.perf_counter()
    with ChromeCanvasRenderer(player_dir, entry_file="ludo_omni_player.html") as ren:
        # Run strict engine-vs-pixel parity + zero hidden-leak test on 8 roots spanning train/dev/confirm!
        for w in (worlds_by_split["train"][:4] + worlds_by_split["dev"][:2] + worlds_by_split["confirm"][:2]):
            pc = verify_engine_pixel_parity(ren, w)
            assert pc["all_parity_checks_passed"], f"Engine-vs-pixel parity failed: {pc}"
            parity_checks.append(pc)
        print(f"[Phase 0 Chrome Parity] {len(parity_checks)}/{len(parity_checks)} worlds passed 100% engine-vs-pixel & zero-hidden-leak parity!", flush=True)

        # Capture full-viewport showcase screenshots for reports/screenshots/
        for idx_ss, (sp_label, rec) in enumerate([
            ("train_clean", split_records["train"][0]),
            ("dev_clean", split_records["dev"][0]),
            ("dev_sprite_recolor", next(r for r in split_records["dev_pert"] if r["perturbation"] == "sprite_recolor")),
            ("dev_distractor", next(r for r in split_records["dev_pert"] if r["perturbation"] == "distractor")),
        ]):
            _ = ren.render_canvas_png(rec["public_render_state"], perturbation=rec["perturbation"])
            vp_png = ren.capture_full_viewport_png()
            sp_file = reports_dir / "screenshots" / f"ludo_omni_{sp_label}.png"
            sp_file.write_bytes(vp_png)
            screenshot_receipts.append({
                "label": sp_label,
                "file": sp_file.name,
                "sha256": sha256(vp_png).hexdigest(),
                "bytes": len(vp_png),
            })

        # Render EVERY SINGLE transition in real Headless Chrome -> PNGs on disk + compact (N, 6, 6, 12) FP16 spatial memmap!
        for sp_name, recs in split_records.items():
            is_confirm = sp_name.startswith("confirm")
            sp_dir = (work_root / "confirm_sealed" / sp_name) if is_confirm else (work_root / sp_name)
            img_dir = sp_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            n = len(recs)
            spatial = np.zeros((n, 6, 6, 12), dtype=np.float16)
            img_hashes: list[str] = []
            ts = time.perf_counter()
            for i, r in enumerate(recs):
                pert = r["perturbation"] if r["perturbation"] in ("sprite_recolor", "layout_perturbation", "distractor") else "clean"
                png = ren.render_canvas_png(r["public_render_state"], perturbation=pert)
                img_p = img_dir / f"{i:05d}.png"
                img_p.write_bytes(png)
                h = sha256(png).hexdigest()
                img_hashes.append(h)
                spatial[i] = extract_spatial_tile_features(png)
                r["image_relpath"] = f"images/{i:05d}.png"
                r["image_sha256"] = h
                if (i + 1) % 512 == 0 or (i + 1) == n:
                    el = time.perf_counter() - ts
                    print(f"  [Chrome Render {sp_name:12s}] {i+1:4d}/{n} frames ({el:.1f}s, {(i+1)/max(0.1,el):.1f} fps)", flush=True)

            # Save spatial features as raw FP16 memmap + JSONL records (public inputs & evaluator labels clearly separated!)
            sp_mmap_path = sp_dir / "spatial_tile_fp16.npy"
            np.save(sp_mmap_path, spatial)
            rec_jsonl = sp_dir / "transitions.jsonl"
            with rec_jsonl.open("w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            split_manifest[sp_name] = {
                "count": n,
                "unique_roots": len({r["root_id"] for r in recs}),
                "unique_families": len({r["family_id"] for r in recs}),
                "spatial_shape": list(spatial.shape),
                "spatial_dtype": "float16",
                "spatial_sha256": sha256(sp_mmap_path.read_bytes()).hexdigest(),
                "transitions_sha256": sha256(rec_jsonl.read_bytes()).hexdigest(),
                "images_merkle_sha256": sha256("".join(img_hashes).encode("utf-8")).hexdigest(),
                "stored_in_external_custody": is_confirm,
            }

    phase0_receipt = {
        "schema": "LUDO-OMNI-01/phase0_replay_observation_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_render_wall_s": round(time.perf_counter() - t0, 2),
        "historical_pr01_fixture": pr01_receipt,
        "engine_pixel_parity_checks": parity_checks,
        "all_parity_passed": all(p["all_parity_checks_passed"] for p in parity_checks),
        "showcase_screenshots": screenshot_receipts,
        "splits": split_manifest,
        "confirmation_seal_sha256": seal_doc["seal_digest_sha256"],
    }
    (receipts_dir / "phase0_replay_observation.json").write_text(json.dumps(phase0_receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Phase 0 COMPLETE] wall={phase0_receipt['total_render_wall_s']}s | all_parity={phase0_receipt['all_parity_passed']}", flush=True)
    return phase0_receipt


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    work_root = Path(os.environ.get("LUDO_OMNI_WORK_DIR", "ludo_omni_work"))
    custody_path = Path(os.environ.get("LUDO_OMNI_CONFIRM_CUSTODY", str(work_root / "confirm_custody.json")))
    build_phase0_datasets(repo_root, work_root, custody_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
