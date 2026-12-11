"""Pre-publish leak audit, path scrubber, and reproducibility-bundle checker for QANDIL-GYM-04.

Ensures:
  1. Zero occurrences of local Windows usernames, absolute local paths, or API keys in committed files.
  2. `tasks/confirmation/` is strictly ABSENT from the repository (only SHA-256 commitments in receipt).
  3. Total directory size is <= 100 MB (safe for direct GitHub commit).
  4. Zero confirmation root IDs appear in `datagoblin_export/qandil_gym_04_microskill_train_lane.jsonl`.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

GYM04 = Path(__file__).resolve().parent

SCRUB_REPLACEMENTS = [
    (r"C:\\Users\\patri\\[^\s\"'`,;)]+", "<LOCAL_PATH>"),
    (r"C:/Users/patri/[^\s\"'`,;)]+", "<LOCAL_PATH>"),
    (r"D:\\neon-ludo-0[12]\\[^\s\"'`,;)]+", "<LOCAL_CAMPAIGN_PATH>"),
    (r"D:/neon-ludo-0[12]/[^\s\"'`,;)]+", "<LOCAL_CAMPAIGN_PATH>"),
]

FORBIDDEN_PATTERNS = [
    re.compile(r"C:\\Users\\patri", re.I),
    re.compile(r"C:/Users/patri", re.I),
    re.compile(r"tinker\.txt", re.I),
    re.compile(r"tml-[A-Za-z0-9_-]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]

TEXT_EXTS = {".json", ".jsonl", ".md", ".txt", ".csv", ".yml", ".yaml"}


def scrub_text_artifacts() -> int:
    touched = 0
    for p in GYM04.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        if "__pycache__" in p.parts:
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        new = raw
        for pat, rep in SCRUB_REPLACEMENTS:
            new = re.sub(pat, rep, new, flags=re.I)
        if new != raw:
            p.write_text(new, encoding="utf-8")
            touched += 1
    return touched


def run_leak_audit() -> dict:
    leaks: list[dict[str, str]] = []
    total_bytes = 0
    for p in GYM04.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        total_bytes += p.stat().st_size
        if p.name == "scrub_and_audit.py":
            continue
        if p.suffix.lower() in TEXT_EXTS or p.suffix.lower() == ".py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for rx in FORBIDDEN_PATTERNS:
                m = rx.search(txt)
                if m:
                    leaks.append({"file": str(p.relative_to(GYM04)), "match": m.group(0)[:60]})

    # Confirm tasks/confirmation/ absent & zero confirmation roots in DataGoblin export
    conf_dir_exists = (GYM04 / "tasks" / "confirmation").exists()
    seal = json.loads((GYM04 / "receipts" / "confirmation_seal_qg04.json").read_text(encoding="utf-8"))
    conf_ids = {c["root_id"] for c in seal["commitments"]}
    dg_leak = 0
    dg_jsonl = GYM04 / "datagoblin_export" / "qandil_gym_04_microskill_train_lane.jsonl"
    if dg_jsonl.exists():
        for line in dg_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("root_id") in conf_ids:
                dg_leak += 1

    mb = round(total_bytes / (1024 * 1024), 3)
    return {
        "total_size_mb": mb,
        "under_100mb_limit": mb <= 100.0,
        "confirmation_dir_absent": not conf_dir_exists,
        "datagoblin_confirmation_leaks": dg_leak,
        "pattern_leaks_count": len(leaks),
        "pattern_leaks": leaks[:20],
        "audit_passed": (mb <= 100.0) and (not conf_dir_exists) and (dg_leak == 0) and (len(leaks) == 0),
    }


def main() -> int:
    scrubbed = scrub_text_artifacts()
    res = run_leak_audit()
    res["files_scrubbed"] = scrubbed
    print(json.dumps(res, indent=2))
    return 0 if res["audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
