import json
import unittest
from gamejinn.gar01 import DungeonBackend, native_binding, tasks
from gamejinn.verify import assess


class NativeDungeonTests(unittest.TestCase):
    def test_native_parity(self):
        b = DungeonBackend()
        for split, count in (("train", 24), ("dev", 3)):
            ts = tasks(split)
            self.assertEqual(len(ts), count)
            for t in ts:
                self.assertTrue(assess(t.case, json.dumps(t.case.reference))["pass"])
                for c in ("reference", "direct"):
                    self.assertTrue(b.evaluate(t, c, "stress")["passed"])
                smoke_bad = b.evaluate(t, "bad_gate", "smoke")
                smoke_direct = b.evaluate(t, "direct", "smoke")
                stress_bad = b.evaluate(t, "bad_gate", "stress")
                stress_direct = b.evaluate(t, "direct", "stress")
                self.assertTrue(smoke_bad["passed"])
                self.assertFalse(stress_bad["passed"])
                # Repaired smoke probe only evaluates and charges win_replay (no locked_replay leakage).
                self.assertEqual(smoke_bad["work_units"], smoke_direct["work_units"])
                self.assertLess(smoke_direct["work_units"], stress_direct["work_units"])
                self.assertEqual(set(smoke_bad["checks"]), {"wiring", "playable"})
                self.assertEqual(set(stress_bad["checks"]), {"wiring", "playable", "gate_regression"})
                self.assertGreaterEqual(stress_direct["elapsed_us"], 1)
                self.assertLess(
                    stress_direct["work_units"],
                    b.evaluate(t, "reference", "stress")["work_units"],
                )

    def test_split_and_binding(self):
        for split in ("test", "routing_test"):
            with self.assertRaises(ValueError):
                tasks(split)
        b = native_binding("4d57ec854297195becdd5e3b427bcf18543fffb6")
        self.assertEqual(b["schema"], "GAR-01/native-binding/v1")
        self.assertTrue(b["headless"])
        self.assertEqual(len(b["evaluator_sha256"]), 64)
