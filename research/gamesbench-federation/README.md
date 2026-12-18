# GamesBench Federation for LudoJinn

Native federated integration of **`GamesBench`** (Tower of Hanoi + Sokoban, MIT license) into `MoralityLabAI/LudoJinn`, preserving GamesBench's native `GameAdapter` environments without approximations while adding:
- Strictly disjoint **train / dev / sealed-confirm** splits across both Hanoi (`16` configs) and Sokoban (`44` solvable configs) with prospective confirmation seal (`receipts/federation_seal.json`).
- **LUDO-OMNI multimodal compatibility:** Native PIL PNG rendering + `(6, 6, 12)` FP16 spatial tile features + pixel-change parity verification.
- **Constructive optimal reference solvers:** Exact 3-peg & Frame–Stewart 4-peg Tower of Hanoi solver + A*/BFS Sokoban solver with sound dead-square & freeze deadlock pruning.
- **Exhaustive upstream solvability audit** (`receipts/upstream_solvability_audit.json`) documenting 4 unsolvable levels in upstream `starter-authored-v2`.
- **Train-only DataGoblin export** (`datagoblin_export/data_corpus_handoff.json`, `64` replay-verified episodes, `1,411` transitions, `0` eval overlap, `$0.00` spend).

- **Full Report:** [REPORT.md](REPORT.md)
- **Provenance Manifest:** [provenance.json](provenance.json)

## Pinned Revisions & License Provenance

| Repository | Role | Pinned Commit | License |
|---|---|---|---|
| `https://github.com/lmmontoya-ai/GamesBench` | Upstream benchmark | `f9289d3a560c0e5e69798267b2f2758ea13b98b6` | MIT |
| `https://github.com/patrickdugan/GamesBench` | Verified fork (`feat/cross-platform-deadlock-openai-compat`) | `0f52f8d3184d21765ce396161fba1bfd69acff44` | MIT |

## Installation & Reproduction

Install the pinned fork (`--no-deps` works because core GamesBench has zero dependencies; `pillow` enables vision rendering):

```bash
pip install --no-deps "git+https://github.com/patrickdugan/GamesBench.git@0f52f8d3184d21765ce396161fba1bfd69acff44"
```

Run the baseline scorecard, upstream solvability audit, vision/replay parity check, and train-only DataGoblin export:

```bash
PYTHONPATH=research/gamesbench-federation python -m gamesbench_fed.evaluate \
  --mode baseline_and_export \
  --receipts-dir research/gamesbench-federation/receipts \
  --export-dir research/gamesbench-federation/datagoblin_export
```

Run a local OpenAI-compatible model (e.g. AMD XDNA2 NPU via `npu_deli.openai_server`, `vLLM`, `llama.cpp`, or `Ollama`) with zero paid API calls:

```bash
PYTHONPATH=research/gamesbench-federation python -m gamesbench_fed.evaluate \
  --mode npu_smoke \
  --receipts-dir research/gamesbench-federation/receipts \
  --base-url http://127.0.0.1:18340/v1 \
  --model dory-npu \
  --max-turns 12
```

Run the CPU-only CI test suite:

```bash
pytest -v tests research/ludo-omni-01/tests research/gamesbench-federation/tests
```
