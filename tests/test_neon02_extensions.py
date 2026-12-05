"""CPU unit tests for NEON-LUDO-02 extensions: OOD structurally novel worlds & RQ-23 DAG memory compactification."""
import json
import unittest

from gamejinn.neon02 import seed_commitment
from gamejinn.neon02_memory import (
    build_dag_notebook,
    evaluate_dag,
    extract_symbolic_certificate,
    render_untagged_prose_notebook,
    run_symbolic_dag_benchmark,
)
from gamejinn.neon02_ood import OOD_FAMILIES, assess_ood, ood_cases


class OodProspectiveTests(unittest.TestCase):
    def test_ood_references_and_sealing(self):
        dev_seed = "a" * 64
        confirm_seed = "b" * 64
        cases = list(ood_cases("nl02_dev", dev_seed, world_count=4))
        self.assertEqual(len(cases), 4 * len(OOD_FAMILIES))
        for c in cases:
            verdict = assess_ood(c, json.dumps(c.reference))
            self.assertTrue(verdict["pass"], f"OOD reference failed: {c.id} -> {verdict}")
            # Reject empty/corrupt JSON
            self.assertFalse(assess_ood(c, "{}")["pass"])
        # Confirmation split blocked without commitment + freeze
        with self.assertRaises(PermissionError):
            list(ood_cases("nl02_confirm", confirm_seed, world_count=2))
        comm = seed_commitment(confirm_seed)
        freeze = {
            "policy_sha256": "1" * 64,
            "checkpoint_sha256": "2" * 64,
            "config_sha256": "3" * 64,
            "train_manifest_sha256": "4" * 64,
            "confirm_seed_commitment": comm,
        }
        conf_cases = list(ood_cases("nl02_confirm", confirm_seed, commitment=comm, freeze=freeze, world_count=2))
        self.assertEqual(len(conf_cases), 10)
        self.assertTrue(all(assess_ood(c, json.dumps(c.reference))["pass"] for c in conf_cases))


class MemoryCompactificationDagTests(unittest.TestCase):
    def test_symbolic_dag_certificate_vs_latest_only(self):
        bench = run_symbolic_dag_benchmark(count=32)
        self.assertEqual(bench["full_pass"], 32)
        self.assertEqual(bench["certificate_pass"], 32)
        self.assertEqual(bench["latest_only_pass"], 0)
        self.assertGreater(bench["byte_reduction_pct"], 75.0)

    def test_untagged_prose_rendering_and_extractor(self):
        nb = build_dag_notebook(7, distractors=60)
        rendered = render_untagged_prose_notebook(nb, target_tokens=2048)
        views = rendered["views"]
        self.assertGreater(rendered["view_bytes"]["full_context"], rendered["view_bytes"]["symbolic_certificate"] * 4)
        # Heuristic untagged extractor must recover all core causal facts including superseded rev_base_0!
        ext = views["learned_untagged_extractor"]
        self.assertIn("rev_base_0", ext)
        self.assertIn("rev_b_stress", ext)
        self.assertIn("rev_tombstone", ext)
        self.assertIn("rev_merge_final", ext)
        self.assertLess(rendered["view_bytes"]["learned_untagged_extractor"], rendered["view_bytes"]["full_context"] * 0.4)


if __name__ == "__main__":
    unittest.main()
