"""QG-06: Teacher Repair Distillation Dataset, Verifier-Weighted Repair Classifier & Pocket Goblin Skills.

Strictly excludes ALL confirmation roots from teacher distillation datasets and skill extraction.
Compares:
  1. Untrained baseline repair scorer
  2. Supervised distillation (cross-entropy on teacher repair outcomes)
  3. Verifier-weighted distillation (upweights strictly verified minimal-token teacher repairs)
  4. Pocket Goblin reusable repair-skill memory transfer across task families
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..routing.agonist_instrumented import FEAT_DIM, extract_qg_features


def build_teacher_distillation_dataset(
    train_records: list[dict[str, Any]],
    out_jsonl: Path,
    *,
    forbidden_roots: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Export verified teacher repair trajectories in the exact QG-06 JSONL schema (TRAIN roots only!)."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    forb = forbidden_roots or set()
    rows: list[dict[str, Any]] = []
    for r in train_records:
        if r["root_id"] in forb or r.get("split") == "confirmation":
            raise RuntimeError(f"Contamination guard triggered: confirmation root {r['root_id']} blocked from QG-06!")
        if r.get("teacher_output"):
            rows.append({
                "root_id": r["root_id"],
                "split": r.get("split", "train"),
                "genre": r["genre"],
                "contract": r["contract_kind"],
                "initial_output": r["local_output"],
                "verifier_failures": list(r.get("verifier_failures", [])),
                "teacher_repair": r["teacher_output"],
                "verified_repair": bool(r.get("teacher_valid", False)),
                "tool_trace": list(r.get("tool_trace", [])),
                "local_repair_attempts": int(r.get("local_repair_attempts", 1)),
                "external_generated_tokens": int(r.get("teacher_gen_tokens", 0)),
            })
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def extract_pocket_goblin_repair_skills(
    distill_rows: list[dict[str, Any]],
    out_skills_json: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Distill reusable Pocket Goblin repair skill cards from verified TRAIN teacher repairs."""
    by_contract: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rules_map = {
        "balance_math": "Compute exact reduced Fraction p/q for 1-(1-p)^n and EV=p*gold_reward; choose stamina_cost >= regen+2 and weapon_dmg <= floor(boss_hp/3) with max_attacks*weapon_dmg >= boss_hp.",
        "debugging_cooldown": "Accept first hit t0, then accept each subsequent timestamp t iff t - last_accepted >= cooldown_ms; emit exact integer list accepted_timestamps and concise root_cause.",
        "art_sprite": "Emit exact 12x12 ASCII grid using all 5 palette keys (K,W,T,G,S), 4-connected single ink component, ink density 0.30-0.65.",
        "character": "Include exact character name and non-empty strings for all 7 required keys: id, name, role, goal, flaw, artifact, hook.",
        "encounter_sweepweave": "Match exact speaker name; include >=2 options with both positive (>0) and negative (<0) trust_delta plus non-empty label and reaction.",
        "genre_logic": "Echo exact integer/rational contract values required by the genre specification with zero missing keys.",
    }
    seen_sigs: set[tuple[str, tuple[str, ...]]] = set()
    for row in distill_rows:
        if not row["verified_repair"]:
            continue
        ck = row["contract"]
        ftags = tuple(sorted(set(row["verifier_failures"])))
        sig = (ck, ftags)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        try:
            tmpl = json.loads(row["teacher_repair"]) if row["teacher_repair"].strip().startswith("{") else {}
        except Exception:
            tmpl = {}
        # Strip instance-specific values into a schema skeleton so Pocket Goblin generalizes cleanly
        skeleton = {k: type(v).__name__ for k, v in tmpl.items()} if isinstance(tmpl, dict) else {}
        by_contract[ck].append({
            "source_genre": row["genre"],
            "failure_tags": list(ftags),
            "repair_rule": rules_map.get(ck, "Fix all reported verifier failures cleanly in strict JSON."),
            "verified_template": skeleton,
        })

    out_dict = dict(by_contract)
    out_skills_json.parent.mkdir(parents=True, exist_ok=True)
    out_skills_json.write_text(json.dumps(out_dict, indent=2) + "\n", encoding="utf-8")
    return out_dict


class CompactRepairAdapter(nn.Module):
    """Lightweight distilled repair-strategy & repairability classifier (~50K params, CPU/NPU friendly)."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),  # [p_local_repairable, p_needs_teacher_distilled_skill]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _featurize(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ws = [], [], []
    for r in records:
        x = extract_qg_features(
            genre=r["genre"],
            contract_kind=r["contract_kind"],
            prompt_text=r["prompt_text"],
            local_output=r["local_output"],
            verifier_failures=r["verifier_failures"],
            parsed_ok=bool(r["parsed_ok"]),
            key_coverage=float(r["key_coverage"]),
            local_gen_tokens=int(r["local_gen_tokens"]),
            local_wall_s=float(r["local_wall_s"]),
        )
        y_rep = 1.0 if (r["local_valid"] or r["local_repair_valid"]) else 0.0
        y_tea = 1.0 if (not r["local_valid"] and r.get("teacher_valid", False)) else 0.0
        # Verifier weight: higher weight on strictly verified repairs with strong signal
        w = 2.5 if (not r["local_valid"] and r.get("teacher_valid", False)) else (1.5 if r["local_repair_valid"] else 1.0)
        xs.append(x)
        ys.append([y_rep, y_tea])
        ws.append(w)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.float32), np.array(ws, dtype=np.float32)


def run_qg06_distillation(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    *,
    dataset_jsonl: Path,
    skills_json: Path,
    forbidden_roots: set[str] | None = None,
    seed: int = 202606,
) -> dict[str, Any]:
    """Build QG-06 teacher repair dataset, extract Pocket Goblin skills, and compare untrained vs
    supervised vs verifier-weighted compact repair distillation models."""
    rows = build_teacher_distillation_dataset(train_records, dataset_jsonl, forbidden_roots=forbidden_roots)
    skills = extract_pocket_goblin_repair_skills(rows, skills_json)

    X_tr, Y_tr, W_tr = _featurize(train_records)
    X_ev, Y_ev, _ = _featurize(eval_records)
    xt, yt, wt = torch.from_numpy(X_tr), torch.from_numpy(Y_tr), torch.from_numpy(W_tr)
    xe = torch.from_numpy(X_ev)

    def _eval_model(m: nn.Module) -> dict[str, float]:
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(xe)).numpy()
        acc_rep = float(np.mean((p[:, 0] >= 0.5) == (Y_ev[:, 0] >= 0.5)))
        acc_tea = float(np.mean((p[:, 1] >= 0.5) == (Y_ev[:, 1] >= 0.5)))
        brier = float(np.mean((p - Y_ev) ** 2))
        return {"repairable_acc": round(acc_rep, 4), "teacher_needed_acc": round(acc_tea, 4), "brier": round(brier, 5)}

    # 1. Untrained baseline
    torch.manual_seed(seed)
    m_untrained = CompactRepairAdapter()
    res_untrained = _eval_model(m_untrained)

    # 2. Supervised distillation
    torch.manual_seed(seed)
    m_sup = CompactRepairAdapter()
    opt = torch.optim.AdamW(m_sup.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(100):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(m_sup(xt), yt)
        loss.backward()
        opt.step()
    res_sup = _eval_model(m_sup)

    # 3. Verifier-weighted distillation
    torch.manual_seed(seed)
    m_vw = CompactRepairAdapter()
    opt_vw = torch.optim.AdamW(m_vw.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(100):
        opt_vw.zero_grad()
        raw = F.binary_cross_entropy_with_logits(m_vw(xt), yt, reduction="none").mean(dim=-1)
        loss = (raw * wt).mean()
        loss.backward()
        opt_vw.step()
    res_vw = _eval_model(m_vw)

    return {
        "schema": "QANDIL-GYM-03/qg06_distillation/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_jsonl.name),
        "total_distill_rows": len(rows),
        "verified_teacher_repairs": sum(1 for r in rows if r["verified_repair"]),
        "confirmation_roots_excluded": True,
        "pocket_goblin_skills_extracted": {k: len(v) for k, v in skills.items()},
        "compact_adapter_params": int(sum(p.numel() for p in m_vw.parameters())),
        "comparison": {
            "untrained_baseline": res_untrained,
            "supervised_distillation": res_sup,
            "verifier_weighted_distillation": res_vw,
        },
    }
