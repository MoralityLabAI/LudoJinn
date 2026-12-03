# GameJinn

GameJinn builds and evaluates specialist LoRAs for Thinking Machines Lab’s **Inkling 2 Mini**. It defaults to original NES/SNES-style top-down action RPGs: tile rooms, readable pixel silhouettes, item-gated dungeons, NPC choices, and small, replayable game systems. Brinewick and the other benchmark worlds use original settings and characters.

## Use the benchmark

```sh
python -m pip install -e .
python -m gamejinn manifest
python -m gamejinn dataset dev
python -m gamejinn route "Profile sprite rendering and enemy pathfinding under a strict frame budget" --router artifacts/trm-router-v1.npz
python -m gamejinn grade dev submission.json
python -m pytest -q
```

A submission maps case IDs to JSON objects with the task's specified output fields. Each case receives a binary strict-pass result and individual checks. The train partition contains 216 examples across eight worlds. Development and held-out each contain 27 cases across three distinct worlds. Each world exercises eight competencies and a dungeon replay. The same nine generator families appear across the partitions, so the held-out run measures transfer to new worlds within these task families.

| LoRA | Routed skills | Evaluation evidence |
| --- | --- | --- |
| Systems | Engine architecture, performance, debugging, game design math | Fixed-step and save contracts, nearest-rank tail latency, cooldown trace, exact probability and expected value, gated positive and negative dungeon replays |
| Visual | Art assets, character design | Pixel grid, transparency, palette, connected silhouette and anchor. Character prop, motivation, voice and stakeholder checks |
| Narrative | Game writing, game design humanities | Branch continuity, distinct choices, trust updates, and structured analysis of incentives, access, counterfactual rules and playtest observations |

The TRM router learns a shared transition over its latent state and candidate distribution with supervision at all three passes. The LDT mesh exposes the unit’s verification state, dependencies, uncertainty, permitted operators, cost estimates and information losses. A confident route selects the corresponding skill and LoRA. A low-confidence route falls back to the base model. A malformed output can trigger one contract-only reconciliation, subject to the same total token budget. Each attempt retains its route and check results.

The verifier executes the dungeon contract and checks structured outputs for the other competencies. Performance inputs are synthetic traces in integer microseconds. Visual constraints are checked at the pixel level. Literary, character and humanities checks cover structure and evidence hooks. Reviewing artistic quality and interpretation still calls for human judgment.

## Run the Inkling pilot

Use a Linux environment or WSL with the official TML renderer. The sampling environment used Tinker 0.40.1, Tinker Cookbook 0.7.1, and `tml-renderers` 0.5.0. Supply `TINKER_API_KEY` or point `--key-file` to an existing file outside the repository. [Official Inkling setup](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/)

```sh
python -m gamejinn.experiment --out runs/inky-mini-v1-low --baseline-only
python -m gamejinn.experiment --out runs/inky-mini-v1-low --confirm
```

The default run schedules two candidate rounds with three rank-16 LoRAs and 24 original SFT examples per adapter per round. The second round uses development shortfalls to rebalance **training** examples. A round replaces the incumbent only when the macro-average first-attempt pass rate improves by at least two points and each competency stays within the registered regression limit. The trainer branches subsequent training from the incumbent. Development selection runs under the same prompt, route, reasoning-effort and token budgets as the base model. The `--confirm` flag evaluates the frozen trained candidate and base model on the held-out partition. If no candidate passed the development gate, the frozen candidate is the highest-scoring trained round and the incumbent remains the base.

The run saves the protocol and split hashes, raw attempts, development comparisons, selection, checkpoint paths and paired scores by world. Repeat a command with the same output directory and configuration to reuse completed artifacts. Tinker keeps training and sampling checkpoints private by default. Use the training checkpoint path with the official download command to obtain local PEFT files. [Tinker checkpoint commands](https://tinker-docs.thinkingmachines.ai/tinker/cli/checkpoint/)

To generate a new artifact, pass a JSON request containing `brief`, `inputs` and `output_fields` to `python -m gamejinn generate request.json --run runs/inky-mini-v1-low`. The command serves the development incumbent after selection. Omit `--run` for base-model sampling. Use `--candidate` when explicitly exploring a trained round that missed the promotion gate.

The measured development baseline passed 14 of 27 cases on the first attempt with reasoning effort 0.2. The committed [baseline receipt](benchmarks/pilot-baseline.json) includes the competency breakdown, the earlier effort calibration and the EvalMath audit hashes.

On native Windows, install `.[tinker-windows]` and run `python -m gamejinn.experiment --renderer hf --out runs/inky-mini-windows --confirm`. This text-only path uses the released Inkling tokenizer and chat template. Tinker runs both training and sampling. Use a fresh output directory so the candidate and baseline always share a renderer.

Download the frozen candidate's three PEFT adapters with `python -m gamejinn.export --run runs/inky-mini-windows --out runs/inky-mini-windows/adapter-bundle`. The bundle manifest binds each adapter to its training and sampling checkpoint, base model, LoRA rank, and file hashes. Supply the Inkling 2 Mini base model explicitly when loading the provider's PEFT export.

The follow-up routing trial selects a deployment separately for each track using the original development scores. It can keep a specialist and fall back to the base model for other skills. The frozen route gets a fresh 27-case comparison across three worlds. The runtime accepts a routed deployment only after it clears the guard on development and confirmation.

```sh
python -m gamejinn.routing_trial --run runs/inky-mini-windows --out runs/inky-mini-routing
python -m gamejinn generate request.json --run runs/inky-mini-windows --routing-run runs/inky-mini-routing
```

The completed Tinker pilot trained three adapters in each of two rounds. The strongest complete adapter set tied the base on the initial held-out macro score at 64.6%. The follow-up uses the round-one Systems and Narrative adapters and the base model for Visual. On fresh confirmation worlds, it passed 17 of 27 cases versus 13 of 27 for the base, raising the macro score from 47.9% to 64.6%. Performance and game design humanities accounted for the increase. The complete scorecards, six training receipts, promotion decisions, and EvalMath hashes are in the [Tinker pilot report](benchmarks/tinker-pilot.json).

## TRM allocator trained on rollouts

The allocator uses the frozen skill router's probabilities to estimate how much a compatible expert improves the chance of a first-attempt pass. Three recurrent passes share weights and refine the estimate. The fit used 27 paired development cases from the saved base and round-one rollouts. It makes a specialist call when the estimated gain reaches 15 percentage points. The base model handles the remaining cases.

```sh
python -m gamejinn.allocation_trial --run runs/inky-mini-windows --routing-run runs/inky-mini-routing --out runs/rollout-trm
python -m gamejinn generate request.json --run runs/inky-mini-windows --allocation-run artifacts/rollout-trm
```

On the existing complete test panel, the learned policy replayed 21 of 27 successful first attempts. The base passed 18 and the previous track gate passed 19. It matched the track gate at 17 passes on the second replay and used six specialist calls versus 21 first-attempt specialist calls for that gate. The one-pass ablation selected the same actions on both panels. The evidence covers retrospective replay and the compatible expert logged for each case. [Rollout allocator results](benchmarks/rollout-trm.json)

## Upstream integrations

Export an original encounter to the SweepWeave schema. The GPTStoryworld checkout supplies its validator and minified SWMD converter.

```sh
python -m gamejinn sweepweave brinewick-0-encounter runs/brinewick.json --gptstoryworld /path/to/GPTStoryworld
```

Audit the frozen experiment with EvalMath’s exact operative-input identity and rational, paired world-level sign-flip test. Three held-out roots support a descriptive pilot. Mechanistic or broad generalization claims would need a separate prospective study with more independent roots and calibrated controls.

```sh
python -m gamejinn audit runs/inky-mini-v1-low --evalmath /path/to/EvalMath
python -m gamejinn audit runs/inky-mini-routing --parent-run runs/inky-mini-windows --evalmath /path/to/EvalMath
```

See the [benchmark notes](benchmarks/methodology.md) for traceability to the underlying work.
