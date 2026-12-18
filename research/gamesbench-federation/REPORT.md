# GamesBench Fork Audit & LudoJinn Federation Report

**Upstream Pinned:** `lmmontoya-ai/GamesBench@f9289d3a560c0e5e69798267b2f2758ea13b98b6` (`MIT`)  
**Verified User Fork:** `patrickdugan/GamesBench@0f52f8d3184d21765ce396161fba1bfd69acff44` (`feat/cross-platform-deadlock-openai-compat`)  
**Paid API Spend:** `$0.00`

---

## 1. Substantive Improvements Landed on `patrickdugan/GamesBench`

Running the upstream test suite on Windows exposed **29 failing tests out of 298** (`29 failed, 269 passed`) plus a correctness defect in Sokoban freeze deadlock detection and a missing zero-dependency local OpenAI-compatible provider. All three issues were fixed and verified on `patrickdugan/GamesBench@0f52f8d3184d21765ce396161fba1bfd69acff44` (**`308 passed, 5 subtests passed, 0 failed`**):

1. **Cross-Platform `.xsb` Manifest Validation (`.gitattributes` + `games_bench/games/sokoban/level_loader.py`):**
   - *Bug:* Without `.gitattributes` enforcing `eol=lf`, Windows checkouts (`core.autocrlf=true`) convert bundled `.xsb` files to CRLF, causing `_sha256_file()` to mismatch `manifest.json` and fail all 29 Sokoban tests.
   - *Fix:* Added `.gitattributes` (`*.xsb text eol=lf`, `*.json text eol=lf`) and updated `validate_level_manifest()` to verify against both raw-byte and LF-canonical SHA-256 digests (preserving strict single-byte tamper rejection).
2. **Sound Sokoban Freeze-Deadlock Detector (`games_bench/games/sokoban/deadlock.py`):**
   - *Bug:* Upstream `_is_axis_blocked()` required *both* sides of an axis to be blocked (`side_blocked[0] and side_blocked[1]`) and only recursed along the same axis. In Sokoban physics, a single wall on *either* side already makes pushing along that axis impossible in both directions; consequently upstream missed canonical **2×2 open box squares**, **2-box wall freezes**, **wall+goal-box freezes**, and **3-box pinwheels**.
   - *Fix:* Replaced with the sound Junghanns–Schaeffer recursive perpendicular freeze rule (wall/OOB on either side, dead squares on both sides, or adjacent box blocked along the perpendicular axis with cycle-safe `visiting` tracking). Verified **0 false positives** across all states along **50 procedural solvable Sokoban solution trajectories** (`test_deadlock_detector_has_zero_false_positives_along_procgen_solutions`).
3. **Zero-Dependency Local `OpenAICompatibleProvider` (`games_bench/llm/providers.py`, `bench/{common,runner_shared,provider}.py`):**
   - Added pure-stdlib `urllib.request` provider (`--provider openai-compatible`, `--base-url`, `--api-key`) with `supports_images = True`, flexible base-URL normalization, native tool-call parsing, and automatic HTTP 400/422 prompt-JSON fallback for local endpoints (`vLLM`, `llama.cpp`, `Ollama`, AMD XDNA2 `npu_deli.openai_server`).

---

## 2. Exhaustive Upstream Sokoban Solvability Audit

Running exhaustive zero-pruning BFS over the complete finite reachable state space of all **11 bundled GamesBench Sokoban levels** (`receipts/upstream_solvability_audit.json`) revealed that **4 of 8 levels in `starter-authored-v2` are mathematically unsolvable from the starting position**:

| Bundled Level ID | Complete Reachable States | Solvable? | Exact Optimal Moves | Fixed `deadlock.py` at Step 0 |
|---|---:|---|---:|---|
| `starter-authored-v1:1` | 2 | Yes | 1 | `False` |
| `starter-authored-v1:2` | 3 | Yes | 2 | `False` |
| `starter-authored-v1:3` | 214 | Yes | 9 | `False` |
| `starter-authored-v2:1` | 2 | Yes | 1 | `False` |
| `starter-authored-v2:2` | 3 | Yes | 2 | `False` |
| `starter-authored-v2:3` | 9 | Yes | 3 | `False` |
| **`starter-authored-v2:4`** | **10** | **No** | — | **`True`** (2-box wall freeze) |
| `starter-authored-v2:5` | 125 | Yes | 12 | `False` |
| **`starter-authored-v2:6`** | **614** | **No** | — | **`True`** (top-wall / corner dead square) |
| **`starter-authored-v2:7`** | **287** | **No** | — | **`True`** (top-wall trap) |
| **`starter-authored-v2:8`** | **52** | **No** | — | **`True`** (2-box wall freeze) |

Our fixed `deadlock.py` achieved **11/11 (100% precision, 100% recall)** separating solvable from unsolvable bundled levels at step 0. In LudoJinn's federated `confirm` split, those 4 unsolvable levels are quarantined out so confirmation solve-rate ceilings remain exact (`100%`).

---

## 3. LudoJinn Federated Splits, Vision Parity & Baseline Scorecard

### 3.1 Vision & Deterministic Replay Parity (`receipts/vision_replay_parity.json`)
- **Tower of Hanoi (`gb_hanoi_tr_p3_d3`):** Real `320×180` PIL render (`showcase_hanoi.png`, `sha256=aa4c7ae0...`), post-move `(6,6,12)` spatial feature max abs diff = **`0.90723`**, tampered `solved=True` claim rejected (`replay_verified=False`).
- **Sokoban (`gb_soko_dev_auth_v1_1`):** Real `172×116` PIL render (`showcase_sokoban.png`, `sha256=f16eb995...`), post-move `(6,6,12)` spatial feature max abs diff = **`0.70276`**, tampered `solved` claim rejected (`replay_verified=False`).

![Showcase Hanoi](receipts/showcase_hanoi.png) ![Showcase Sokoban](receipts/showcase_sokoban.png)

### 3.2 Separate Domain Baseline Scorecards (`receipts/baseline_scorecard.json`)

**Tower of Hanoi** (disjoint splits: `8` train / `4` dev / `4` sealed confirm; `confirm_seal_sha256` locked in `federation_seal.json`):

| Split | `optimal_solver` Solve / Mean Moves | `heuristic` Solve / Mean Moves | `legal_random` Solve / Mean Moves | Replay Verified |
|---|---:|---:|---:|---|
| Train (`n=8`) | **100.0%** / 12.50 | 25.0% / 47.00 | 0.0% / 50.00 | 100% |
| Dev (`n=4`) | **100.0%** / 27.00 | 0.0% / 108.00 | 0.0% / 108.00 | 100% |
| Confirm (`n=4`) | **100.0%** / 48.00 | 0.0% / 192.00 | 0.0% / 192.00 | 100% |

**Sokoban** (disjoint splits: `24` train procgen / `10` dev [3 `v1` + 7 procgen] / `10` confirm [4 solvable `v2` + 6 procgen]):

| Split | `optimal_solver` Solve / Deadlock / Moves | `heuristic` Solve / Deadlock / Moves | `legal_random` Solve / Deadlock / Moves | Replay Verified |
|---|---:|---:|---:|---|
| Train (`n=24`) | **100.0%** / 0.0% / 5.00 | 87.5% / 0.0% / 33.96 | 45.8% / 41.7% / 44.75 | 100% |
| Dev (`n=10`) | **100.0%** / 0.0% / 6.90 | 90.0% / 0.0% / 41.50 | 50.0% / 40.0% / 71.90 | 100% |
| Confirm (`n=10`) | **100.0%** / 0.0% / 4.70 | 100.0% / 0.0% / 7.90 | 50.0% / 50.0% / 20.20 | 100% |

---

## 4. DataGoblin First-Party Experience Export & Live NPU Status

- **DataGoblin Handoff (`datagoblin_export/data_corpus_handoff.json`):** Exported `64` strictly **train-only** replay-verified episodes (`1,411` verified transitions, `0` rejected, `55` solved + `9` failed tagged honestly, `0` dev/confirm overlap, `DataCorpusHandoff/v1`, MIT provenance, `gamesbench_verified_train.jsonl`).
- **Live Local NPU Qualification Status (Honest Deferral):** An existing `dory-npu` (`amd-xdna2-npu-deli`) server on port `18340` was actively saturated by concurrent host workloads (probe timed out after `25.05 s`, host Windows commit charge at `91.3%`). Per non-destructive host-coordination policy, the existing NPU server was left untouched and no NPU smoke receipt was fabricated; end-to-end HTTP tool-calling via `OpenAICompatibleProvider` → `run_tool_calling_episode` → `SokobanGameAdapter` is verified via live loopback HTTP server in `tests/test_gamesbench_federation.py`.

---

## 5. Draft Upstream PR Summary (For Human Approval Before Opening)

> **Policy Note:** Per external-repository conduct policy, no upstream PR or comment has been opened on `lmmontoya-ai/GamesBench`. Below is a concise PR summary ready to submit from `patrickdugan/GamesBench:feat/cross-platform-deadlock-openai-compat` upon human approval:
>
> **Title:** Fix Windows XSB manifest validation, Sokoban freeze-deadlock detection, and add local OpenAI-compatible provider
>
> **Summary:**
> 1. **Cross-platform `.xsb` SHA-256 verification:** Adds `.gitattributes` (`eol=lf` for `*.xsb`/`*.json`) and LF-canonical SHA-256 matching in `level_loader.py` so bundled Sokoban governance checks pass on Windows checkouts while preserving tamper rejection (fixes 29 test failures on Windows).
> 2. **Sound Sokoban freeze-deadlock rule:** Updates `deadlock.py` to check either-side wall blocking, both-side dead-square blocking, and recursive perpendicular box blocking (catching 2×2 box squares, 2-box wall freezes, and 3-box pinwheels; verified 0 false positives across 50 procedural solution trajectories). Also notes that 4 levels in `starter-authored-v2` (`v2:4`, `v2:6`, `v2:7`, `v2:8`) are exhaustively unsolvable from the initial state (left untouched to preserve existing hashes pending maintainer preference).
> 3. **Zero-dependency `OpenAICompatibleProvider`:** Adds `--provider openai-compatible` (`--base-url`, `--api-key`) using stdlib `urllib.request` with image support and automatic prompt-JSON fallback when local servers reject `tools`/`tool_choice`.
> 4. **Tests:** `pytest -q` passes `308 passed, 5 subtests passed` on Windows.
