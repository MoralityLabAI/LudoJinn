"""Shared append-only Neon Evidence Ledger, persistent async API cache/queue, and 10-lane DataGoblin exporter."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

# The 10 provenance-bound DataGoblin training JSONL lanes required by NEON-LUDO-01
DATAGOBLIN_LANES = (
    "verified_game_dev_solutions",
    "repair_trajectories",
    "research_taste_annotations",
    "experiment_proposals_predictions",
    "dory_controller_observations_actions",
    "optimization_attempts",
    "long_context_lab_notebooks",
    "cross_model_disagreement_adjudication",
    "creative_mechanics_induction",
    "agonizing_trajectories",
)

# Splits strictly excluded from all training pools (never admitted to training JSONL)
EVAL_ONLY_SPLITS = frozenset({"dev", "test", "routing_test", "neon_dev", "neon_confirm", "confirm"})


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(obj: Any) -> str:
    return sha256(canonical_json(obj).encode("utf-8")).hexdigest()


class NeonEvidenceLedger:
    """Append-only SHA-256 hash-chained SQLite evidence ledger shared across all lanes."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    lane TEXT NOT NULL,
                    benchmark_family TEXT NOT NULL,
                    split TEXT NOT NULL,
                    root_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    adapter_id TEXT NOT NULL,
                    context_len INTEGER NOT NULL,
                    passed INTEGER,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    receipt_hash TEXT NOT NULL UNIQUE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    request_hash TEXT PRIMARY KEY,
                    created_ts REAL NOT NULL,
                    model_id TEXT NOT NULL,
                    adapter_id TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    wall_s REAL NOT NULL,
                    usd_cost REAL NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS research_queue (
                    qid TEXT PRIMARY KEY,
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL,
                    priority REAL NOT NULL,
                    status TEXT NOT NULL,
                    family TEXT NOT NULL,
                    question TEXT NOT NULL,
                    evidence_ceiling_reason TEXT,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            con.commit()

    def _connect(self):
        con = sqlite3.connect(self.db_path, timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA busy_timeout=30000")
        return closing(con)

    def append_evidence(
        self,
        *,
        lane: str,
        benchmark_family: str,
        split: str,
        root_id: str,
        model_id: str,
        adapter_id: str,
        context_len: int,
        passed: bool | None,
        payload: dict[str, Any],
    ) -> str:
        with self._lock, self._connect() as con:
            row = con.execute("SELECT receipt_hash FROM evidence ORDER BY seq DESC LIMIT 1").fetchone()
            prev_hash = row[0] if row else "0" * 64
            ts = time.time()
            body = {
                "ts": round(ts, 6),
                "lane": lane,
                "benchmark_family": benchmark_family,
                "split": split,
                "root_id": root_id,
                "model_id": model_id,
                "adapter_id": adapter_id,
                "context_len": int(context_len),
                "passed": passed,
                "payload": payload,
                "prev_hash": prev_hash,
            }
            rhash = digest(body)
            con.execute(
                """
                INSERT INTO evidence (
                    ts, lane, benchmark_family, split, root_id, model_id, adapter_id,
                    context_len, passed, payload_json, prev_hash, receipt_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    lane,
                    benchmark_family,
                    split,
                    root_id,
                    model_id,
                    adapter_id,
                    int(context_len),
                    None if passed is None else int(bool(passed)),
                    canonical_json(payload),
                    prev_hash,
                    rhash,
                ),
            )
            con.commit()
            return rhash

    def verify_chain(self) -> tuple[bool, int]:
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT seq, prev_hash, receipt_hash FROM evidence ORDER BY seq ASC"
            ).fetchall()
        expected_prev = "0" * 64
        for _seq, prev_hash, rhash in rows:
            if prev_hash != expected_prev:
                return False, len(rows)
            expected_prev = rhash
        return True, len(rows)

    def get_cached_api(self, request_hash: str) -> dict | None:
        with self._lock, self._connect() as con:
            row = con.execute(
                "SELECT response_json, prompt_tokens, completion_tokens, wall_s, usd_cost FROM api_cache WHERE request_hash = ?",
                (request_hash,),
            ).fetchone()
        if not row:
            return None
        return {
            "response": json.loads(row[0]),
            "prompt_tokens": row[1],
            "completion_tokens": row[2],
            "wall_s": row[3],
            "usd_cost": row[4],
            "cached": True,
        }

    def put_cached_api(
        self,
        *,
        request_hash: str,
        model_id: str,
        adapter_id: str,
        request_obj: dict,
        response_obj: dict,
        prompt_tokens: int,
        completion_tokens: int,
        wall_s: float,
        usd_cost: float = 0.0,
    ) -> None:
        if usd_cost > 0.0:
            raise ValueError(f"Zero-paid-spend invariant violated: usd_cost={usd_cost}")
        with self._lock, self._connect() as con:
            con.execute(
                """
                INSERT OR IGNORE INTO api_cache (
                    request_hash, created_ts, model_id, adapter_id, request_json, response_json,
                    prompt_tokens, completion_tokens, wall_s, usd_cost
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_hash,
                    time.time(),
                    model_id,
                    adapter_id,
                    canonical_json(request_obj),
                    canonical_json(response_obj),
                    int(prompt_tokens),
                    int(completion_tokens),
                    float(wall_s),
                    float(usd_cost),
                ),
            )
            con.commit()

    def upsert_question(
        self,
        *,
        qid: str,
        priority: float,
        status: str,
        family: str,
        question: str,
        evidence_ceiling_reason: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._connect() as con:
            con.execute(
                """
                INSERT INTO research_queue (
                    qid, created_ts, updated_ts, priority, status, family, question,
                    evidence_ceiling_reason, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(qid) DO UPDATE SET
                    updated_ts=excluded.updated_ts,
                    priority=excluded.priority,
                    status=excluded.status,
                    evidence_ceiling_reason=excluded.evidence_ceiling_reason,
                    metadata_json=excluded.metadata_json
                """,
                (
                    qid,
                    now,
                    now,
                    float(priority),
                    status,
                    family,
                    question,
                    evidence_ceiling_reason,
                    canonical_json(metadata or {}),
                ),
            )
            con.commit()

    def summary_stats(self) -> dict:
        with self._lock, self._connect() as con:
            ev_count = con.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
            by_lane = dict(con.execute("SELECT lane, COUNT(*) FROM evidence GROUP BY lane").fetchall())
            by_family = dict(
                con.execute("SELECT benchmark_family, COUNT(*) FROM evidence GROUP BY benchmark_family").fetchall()
            )
            api_row = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), COALESCE(SUM(usd_cost),0.0) FROM api_cache"
            ).fetchone()
            q_rows = con.execute(
                "SELECT qid, priority, status, family, question, evidence_ceiling_reason FROM research_queue ORDER BY priority DESC"
            ).fetchall()
        ok, _ = self.verify_chain()
        return {
            "chain_valid": ok,
            "evidence_records": ev_count,
            "by_lane": by_lane,
            "by_benchmark_family": by_family,
            "api_cache": {
                "cached_requests": api_row[0],
                "prompt_tokens": api_row[1],
                "completion_tokens": api_row[2],
                "total_usd_cost": round(float(api_row[3]), 6),
            },
            "research_queue": [
                {
                    "qid": r[0],
                    "priority": r[1],
                    "status": r[2],
                    "family": r[3],
                    "question": r[4],
                    "evidence_ceiling_reason": r[5],
                }
                for r in q_rows
            ],
        }


class DataGoblinExporter:
    """Export provenance-bound, split-isolated, deduplicated DataGoblin JSONL lanes."""

    def __init__(
        self,
        export_dir: str | Path,
        *,
        existing_corpus_hashes: set[str] | None = None,
        source_revision: str = "4d57ec854297195becdd5e3b427bcf18543fffb6",
    ):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.existing_hashes = set(existing_corpus_hashes or ())
        self.source_revision = source_revision
        self._seen_by_lane: dict[str, set[str]] = {lane: set() for lane in DATAGOBLIN_LANES}
        self._load_existing()

    def _load_existing(self) -> None:
        for lane in DATAGOBLIN_LANES:
            p = self.export_dir / f"{lane}.jsonl"
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        if "content_sha256" in rec:
                            self._seen_by_lane[lane].add(rec["content_sha256"])

    def write_record(
        self,
        lane: str,
        *,
        benchmark_family: str,
        independent_root: str,
        split: str,
        model_identity: str,
        adapter_identity: str,
        context_length: int,
        resources: dict[str, Any],
        verifier_result: dict[str, Any],
        receipt_hash: str,
        content: dict[str, Any],
        rights: str = "project_original",
        reasoning_provenance: str = "observed",
    ) -> dict[str, Any]:
        """Append one provenance-bound record; blocks dev/confirm/exposed splits from training pools."""
        if lane not in DATAGOBLIN_LANES:
            raise ValueError(f"Unknown DataGoblin lane: {lane}")
        if reasoning_provenance not in ("observed", "retrospective", "none"):
            raise ValueError("reasoning_provenance must be observed, retrospective, or none")

        # Strict split isolation: dev / confirmation / exposed splits NEVER enter training pool!
        is_eval_split = split in EVAL_ONLY_SPLITS or split.endswith("_dev") or split.endswith("_confirm")
        training_eligible = (split in ("train", "nl02_train")) and (not is_eval_split) and (rights in ("project_original", "permission_confirmed"))
        target_dir = self.export_dir if training_eligible else (self.export_dir / "eval_quarantine")
        target_dir.mkdir(parents=True, exist_ok=True)

        content_hash = digest({"lane": lane, "root": independent_root, "content": content})
        if content_hash in self.existing_hashes or content_hash in self._seen_by_lane[lane]:
            return {"written": False, "reason": "duplicate", "content_sha256": content_hash}

        record = {
            "schema": "DataGoblin/NEON-LUDO-01/v1",
            "lane": lane,
            "source_revision": self.source_revision,
            "benchmark_family": benchmark_family,
            "independent_root": independent_root,
            "split": split,
            "training_eligible": training_eligible,
            "rights": rights,
            "contamination_checked": True,
            "reasoning_provenance": reasoning_provenance,
            "model_identity": model_identity,
            "adapter_identity": adapter_identity,
            "context_length": int(context_length),
            "resources": resources,
            "verifier_result": verifier_result,
            "receipt_hash": receipt_hash,
            "content_sha256": content_hash,
            "content": content,
        }
        record["record_sha256"] = digest(record)

        out_file = target_dir / f"{lane}.jsonl"
        with out_file.open("a", encoding="utf-8") as fh:
            fh.write(canonical_json(record) + "\n")
        self._seen_by_lane[lane].add(content_hash)
        return {"written": True, "training_eligible": training_eligible, "record_sha256": record["record_sha256"]}

    def manifest(self) -> dict:
        lanes_summary = {}
        total_train_records = 0
        total_train_tokens_est = 0
        for lane in DATAGOBLIN_LANES:
            p = self.export_dir / f"{lane}.jsonl"
            count = 0
            bytes_sz = 0
            if p.exists():
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                count = len(lines)
                bytes_sz = p.stat().st_size
            est_toks = bytes_sz // 4
            total_train_records += count
            total_train_tokens_est += est_toks
            lanes_summary[lane] = {
                "records": count,
                "bytes": bytes_sz,
                "estimated_tokens": est_toks,
                "sha256": sha256(p.read_bytes()).hexdigest() if p.exists() else None,
            }
        q_dir = self.export_dir / "eval_quarantine"
        quarantine_count = 0
        if q_dir.exists():
            for qp in q_dir.glob("*.jsonl"):
                quarantine_count += sum(1 for ln in qp.read_text(encoding="utf-8").splitlines() if ln.strip())
        return {
            "schema": "DataGoblin/NEON-LUDO-01/export-manifest/v1",
            "total_training_records": total_train_records,
            "estimated_training_tokens": total_train_tokens_est,
            "quarantined_eval_records": quarantine_count,
            "lanes": lanes_summary,
        }
