# GameJinn benchmark methodology

The first benchmark targets original 8-bit and 16-bit-style action RPGs. Every world has local stakeholders, a material resource or prop, and a small set of rooms. Seeds, authoritative inputs, and reference artifacts are versioned in `gamejinn/data.py`. The scorer compares typed values, tests rational equality, or runs the applicable replay. A correct alternative sprite or encounter may satisfy the same contract as the reference.

The primary outcome is strict first-attempt pass, averaged with equal weight per competency. A secondary outcome applies the same score after one publicly verifiable format repair. Coverage, generated token counts, root counts, and paired world outcomes travel with both scores. Case variants share world and generator structure. Count worlds for paired analysis and describe the shared generators when interpreting results. Holdout access is controlled by the experiment order. The public fixture generators also allow reproduction and scorer auditing.

The routing follow-up uses the same guard within each specialist's competencies and selects its checkpoint using the development scorecard. It freezes the selected route and a new three-world fixture digest before sampling. The initial pilot's held-out worlds remain a separate readout.

## Benchmark sources and implementation

- **GameDevBench** grades localized engine changes involving scenes and assets. GameJinn uses executable checks on artifact semantics, including edge topology, event ordering, and sprite constraints. [ICML paper](https://proceedings.mlr.press/v306/chi26a.html)
- **GameCraft-Bench** evaluates whole Godot projects with build gates and replay evidence. GameJinn applies the replay pattern to a small tile-room dungeon with an item gate, a completion trace, and a negative trace. [GameCraft-Bench paper](https://arxiv.org/abs/2606.17861)
- **GameASG-Bench** distinguishes basic artifact validity from behavioral checks and strict task success. GameJinn records JSON validity, individual verifier outcomes and strict pass separately. [GameASG-Bench paper](https://arxiv.org/abs/2609.21293)
- **CEGame-Bench** derives play acceptance from a design contract. GameJinn exposes the legal room graph, budget and state rules in the prompt and evaluates submitted replays against a separate simulator. [CEGame-Bench paper](https://arxiv.org/abs/2610.26098)
- **OCTAVE** reports capability-level results for generated games. GameJinn retains an eight-competency scorecard and macro-averages it so that architecture’s extra replay case cannot dominate the result. [OCTAVE paper](https://arxiv.org/abs/2611.17681)
- **OpenGame** maintains reusable generation and debugging skills. GameJinn ships skill prompts that bind preparation to validation and keeps replay steps within the debugging contract. [OpenGame paper](https://arxiv.org/abs/2604.18394)
- **Mechanics–Dynamics–Aesthetics** links rules and player experience. GameJinn extends that scaffold into stakeholders, incentives, interpretation, a counterfactual rule and a playtest observation. Human readers can score coherence, originality, treatment of stakeholders, and whether the proposed observation would distinguish the readings. [MDA paper](https://aaai.org/papers/ws04-04-001-mda-a-formal-approach-to-game-design-and-game-research/)

## Local research lineage

- **GPTStoryworld** informs bounded encounter prompts with explicit state and valid branches. The export bridge calls the checkout’s SweepWeave validator and SWMD converter and records both tool hashes. [GPTStoryworld format guide](https://github.com/MoralityLabAI/GPTStoryworld/blob/main/storyworld_format_guide.md)
- **EvalMath** supplies exact input hashing and clustered, paired inference. The run retains the first response before any repair, locks the development choice before held-out sampling, and uses world-level paired effects in the audit. [EvalMath](https://github.com/MoralityLabAI/EvalMath)
- **TRM and HybridTRMLDT** inform the shared recurrent route update and explicit controller state. GameJinn uses a trained task router with closed-loop contract verification, dependencies, and a budgeted fallback. [TRM paper](https://arxiv.org/abs/2510.04871) · [HybridTRMLDT](https://github.com/MoralityLabAI/HybridTRMLDT)
