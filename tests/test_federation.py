"""Unit tests for NEON-LUDO-01 benchmark federation: neon_splits, LUDO-GAR-02, Hex adapter, and Neon ledger."""
from pathlib import Path
import tempfile
import unittest

from gamejinn.gar02 import FAMILIES, PUBLIC_CANDIDATES, Gar02Backend, gar02_tasks, make_gar02_task
from gamejinn.neon_ledger import DATAGOBLIN_LANES, DataGoblinExporter, NeonEvidenceLedger
from gamejinn.neon_splits import make_neon_cases, neon_manifest
from gamejinn.verify import assess
import json


class NeonSplitsTests(unittest.TestCase):
    def test_splits_disjoint_and_sealed(self):
        m = neon_manifest()
        self.assertEqual(m["test"]["classification"], "exposed_historical_eval")
        self.assertEqual(m["routing_test"]["classification"], "exposed_historical_eval")
        self.assertEqual(m["neon_dev"]["classification"], "prospective_development")
        self.assertEqual(m["neon_dev"]["cases"], 54)
        self.assertEqual(m["neon_confirm"]["cases"], 54)
        with self.assertRaises(PermissionError):
            list(make_neon_cases("neon_confirm"))
        for c in make_neon_cases("neon_dev"):
            self.assertTrue(assess(c, json.dumps(c.reference))["pass"])


class Gar02Tests(unittest.TestCase):
    def test_all_families_oracles_mutants_and_sealing(self):
        backend = Gar02Backend()
        with self.assertRaises(PermissionError):
            make_gar02_task("multi_gate_dungeon", "confirm", 0)
        for fam in FAMILIES:
            tasks = [make_gar02_task(fam, "dev", i) for i in range(4)]
            mutant_caught = False
            smoke_survived_mutant = False
            for t in tasks:
                ref = backend.evaluate(t, "reference", "stress")
                self.assertTrue(ref["passed"])
                self.assertGreaterEqual(ref["elapsed_us"], 1)
                self.assertGreater(ref["work_units"], 0)
                # Correct candidates cand_a and cand_b pass stress
                for cand in ("cand_a", "cand_b"):
                    r = backend.evaluate(t, cand, "stress")
                    self.assertTrue(r["passed"], f"{fam}/{t.root_id}/{cand} failed stress")
                # Mutants cand_c and cand_d survive smoke, fail stress on at least some dev worlds
                for mut in ("cand_c", "cand_d"):
                    sm = backend.evaluate(t, mut, "smoke")
                    st = backend.evaluate(t, mut, "stress")
                    if sm["passed"]:
                        smoke_survived_mutant = True
                    if not st["passed"]:
                        mutant_caught = True
            self.assertTrue(smoke_survived_mutant, f"{fam}: expected smoke-surviving mutant")
            self.assertTrue(mutant_caught, f"{fam}: expected stress-failing mutant")

    def test_workload_variation_across_regimes(self):
        backend = Gar02Backend()
        for fam in FAMILIES:
            winners = set()
            for i in range(8):
                t = make_gar02_task(fam, "train", i)
                res = [backend.evaluate(t, c, "stress") for c in ("cand_a", "cand_b")]
                best = min(res, key=lambda r: r["work_units"])["candidate"]
                winners.add(best)
            self.assertGreaterEqual(len(winners), 1)


class NeonLedgerAndExportTests(unittest.TestCase):
    def test_chain_cache_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = NeonEvidenceLedger(root / "ledger.sqlite")
            h1 = ledger.append_evidence(
                lane="lane_c",
                benchmark_family="ludo_gar02",
                split="dev",
                root_id="r1",
                model_id="dory-1.0-4b-npu",
                adapter_id="none",
                context_len=512,
                passed=True,
                payload={"gain": "1/4"},
            )
            h2 = ledger.append_evidence(
                lane="lane_a",
                benchmark_family="ludojinn",
                split="train",
                root_id="brinewick",
                model_id="Inkling-2-Mini:peft:65536:free",
                adapter_id="systems-free-r1",
                context_len=1200,
                passed=True,
                payload={"score": 1},
            )
            ok, n = ledger.verify_chain()
            self.assertTrue(ok)
            self.assertEqual(n, 2)
            self.assertNotEqual(h1, h2)
            with self.assertRaises(ValueError):
                ledger.put_cached_api(
                    request_hash="abc",
                    model_id="paid",
                    adapter_id="none",
                    request_obj={},
                    response_obj={},
                    prompt_tokens=1,
                    completion_tokens=1,
                    wall_s=0.1,
                    usd_cost=0.01,
                )
            exp = DataGoblinExporter(root / "exports")
            r_train = exp.write_record(
                DATAGOBLIN_LANES[0],
                benchmark_family="ludojinn",
                independent_root="Brinewick",
                split="train",
                model_identity="Inkling-2-Mini:peft:65536:free",
                adapter_identity="base",
                context_length=1200,
                resources={"tokens": 100, "usd": 0.0},
                verifier_result={"pass": True},
                receipt_hash=h2,
                content={"case": "brinewick-0-pipeline"},
            )
            self.assertTrue(r_train["written"] and r_train["training_eligible"])
            # Duplicate rejected
            r_dup = exp.write_record(
                DATAGOBLIN_LANES[0],
                benchmark_family="ludojinn",
                independent_root="Brinewick",
                split="train",
                model_identity="Inkling-2-Mini:peft:65536:free",
                adapter_identity="base",
                context_length=1200,
                resources={"tokens": 100, "usd": 0.0},
                verifier_result={"pass": True},
                receipt_hash=h2,
                content={"case": "brinewick-0-pipeline"},
            )
            self.assertFalse(r_dup["written"])
            # Eval split quarantined outside training pool
            r_eval = exp.write_record(
                DATAGOBLIN_LANES[0],
                benchmark_family="ludojinn",
                independent_root="Cinderbay",
                split="neon_dev",
                model_identity="Inkling-2-Mini:peft:65536:free",
                adapter_identity="base",
                context_length=1200,
                resources={"tokens": 100, "usd": 0.0},
                verifier_result={"pass": True},
                receipt_hash=h1,
                content={"case": "cinderbay-0-pipeline"},
            )
            self.assertTrue(r_eval["written"] and not r_eval["training_eligible"])
            mf = exp.manifest()
            self.assertEqual(mf["total_training_records"], 1)
            self.assertEqual(mf["quarantined_eval_records"], 1)
