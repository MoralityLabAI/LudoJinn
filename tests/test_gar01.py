import unittest
from gamejinn.gar01 import DungeonBackend, tasks
from gamejinn.verify import assess
import json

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
                self.assertTrue(b.evaluate(t, "bad_gate", "smoke")["passed"])
                self.assertFalse(b.evaluate(t, "bad_gate", "stress")["passed"])
                self.assertLess(b.evaluate(t, "direct", "stress")["work_units"],
                                b.evaluate(t, "reference", "stress")["work_units"])
    def test_split(self):
        for split in ("test", "routing_test"):
            with self.assertRaises(ValueError):
                tasks(split)
