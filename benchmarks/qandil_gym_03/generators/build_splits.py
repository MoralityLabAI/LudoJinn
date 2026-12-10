"""CLI entrypoint to generate 24 train / 6 dev / 12 sealed confirmation roots."""
from __future__ import annotations

import argparse
from pathlib import Path
from . import build_split_suite


def main() -> int:
    ap = argparse.ArgumentParser(description="Build QANDIL-GYM-03 splits with sealed confirmation hashes.")
    ap.add_argument("--gym-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--custody", type=Path, required=True)
    ap.add_argument("--materialize-confirmation", action="store_true")
    args = ap.parse_args()

    out = build_split_suite(
        args.gym_root,
        private_custody_file=args.custody,
        materialize_confirmation=args.materialize_confirmation,
    )
    for sp, items in out["manifest"]["splits"].items():
        solv = sum(1 for x in items if x["solvable"])
        steps = [x["optimal_steps"] for x in items[:6]]
        print(f"{sp:12s}: {len(items):2d} roots | solvable={solv}/{len(items)} | sample_steps={steps}")
    print("confirmation_seal_sha256:", out["seal"]["aggregate_seal_sha256"])
    print("tasks/confirmation materialized:", (args.gym_root / "tasks" / "confirmation").exists())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
