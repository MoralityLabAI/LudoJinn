# Qandil Inductive Benchmark: 12 Skills & Objective Contract Reference

Build a zero-dependency, immediately playable HTML5 Canvas + WebAudio Crystalis-like top-down Action-RPG
with respectful Islamic Golden Age themes (girih/zellige geometry, qandil lanterns, astrolabe, qanat aqueducts,
amanah/shura/hikma/mizan, Maqam Hijaz chimes) and Zelda-style secrets (cracked walls C, push blocks onto rosettes R,
water ~ frozen into ice bridges I, unlit braziers, illusion walls F, harmonic chimes).

## Exact Verifier Tracks (Total Core = 100 pts + Richness Bonus)
- Track A (30 pts, REAL headless Chrome CDP): `index.html` + `src/engine.js` -> `<canvas width="512" height="384">`, 0 JS errors, 0 HTTP >= 400 errors, >=12 distinct colors (`std > 6.0`), holding `ArrowRight`/`d` visibly moves player sprite (`move_diff > 0.08`), holding+releasing `Space` charges Lv1-Lv3 blade and fires visible elemental beam/slash (`action_diff > 0.03`), keys `1`-`4` switch blades, `e` interacts, `rAF p95 < 80ms`.
- Track B (36 pts, exact `gamejinn.verify` contracts in `data/`):
  1. `data/sprites.json`: `{id: {width:12, height:12, symbols:[...], anchor:[6,8], pixels:[12 strings of len 12, all symbols used, non-'.' 4-connected, row 8 col 6 opaque], origin:[6,8], filter:'nearest'}}`
  2. `data/characters.json`: `[{inputs:{name, allowed_roles, prop, trade, pressure, stakeholders}, artifact:{name, role, silhouette, goal, voice, counterpart}}]`
  3. `data/encounters_contracts.json`: `{enc_id: {inputs:{speaker, prop, rooms:[r1,r2]}, artifact:{speaker, line, options:[{label, reaction, trust_delta:1, next_room:r1},{label, reaction, trust_delta:-1, next_room:r2}]}}}` (+ `data/encounters.json` mapping `{enc_id: artifact}`)
  4. `data/humanities.json`: `[{inputs:{groups:[...]}, artifact:{stakeholders:[...], mechanic (mentions 'token'), dynamic, interpretation, counterfactual (mentions 'wait'), playtest}}]` (all 5 prose fields distinct, 12..240 chars, >=3 words)
  5. `data/balance_math.json`: `{loot_tables:[{id, draws, charm_probability, at_least_one, mean_shards}], combat_economy:{boss_hp, max_turns, stamina_cap, regen_per_turn, weapon_dmg, stamina_cost, drop_prob, gold_reward, ev_gold_band:[lo,hi]}}` (exact reduced fractions!)
  6. `data/debug_and_perf.json`: `{frame_budget_us:16660, cooldown_case:{inputs:{start_hp, damage, cooldown_frames, contacts:[...]}, artifact:{write_cooldown_at:'accepted_contact', blocked_when:'frame_lt_ready', hp_trace:[...]}}}`
- Track C (24 pts, `data/world_rooms.json` BFS solver): `title`, `start:{room,x,y}`, `rooms:[{id,title,region,biome,grid:[12 strings of len 16],exits:[{x,y,targetRoom,targetX,targetY}],npcs,enemies:[{id,name,boss,x,y,hp,maxHp,damage,weakTo,rewardBlade}],chests:[{id,x,y,rewardBlade,hidden,revealFlag,requiresSecret}],secrets:[{id,kind,requiresBlade,requiresLevel,flag,label}]}]`. Every exit targetX/targetY MUST land on `.` or `D`! Start with `wind`; make `water`, `flame`, `resonance` all obtainable through gated secrets/bosses (>=3 secrets, >=1 gated behind non-wind blade, >=1 defeatable boss).
- Track D (10 pts): rich Islamic Golden Age, Crystalis, and Zelda vocabulary across authored files.


---
### SKILL: art_assets
---
name: gamejinn-art-assets
description: Design a legible silhouette before adding detail.
---

Design a legible silhouette before adding detail. Respect grid size, palette and transparency. Check sprite anchoring, connected opaque pixels and nearest-neighbor scaling, then inspect the asset at native size against contrasting backgrounds.

---
### SKILL: character_design
---
name: gamejinn-character-design
description: Give the character a gameplay function, a distinctive silhouette with a concrete prop, and a goal tied to the local situation.
---

Give the character a gameplay function, a distinctive silhouette with a concrete prop, and a goal tied to the local situation. Give another stakeholder a credible reason to disagree. Write a line that shows how the character speaks under pressure.

---
### SKILL: crystalis_action_rpg
---
name: crystalis-action-rpg
description: Inductively design and build a top-down 2D Crystalis-inspired real-time action-RPG engine and progression loop from scratch.
---

# Crystalis-Style Top-Down Action-RPG Skill

## Core Gameplay Pillars (Inductive Requirements)
1. **Real-Time Top-Down Exploration & Combat:**
   - Fixed-timestep 60 FPS update loop separating `input -> simulation -> collision -> event_commit -> render`.
   - Smooth 4/8-direction player movement on a 16x12 (or equivalent) tile room grid with clean wall sliding and zero corner-snagging.
   - Real-time melee slash plus **hold-to-charge elemental blade gauge** with 3 distinct tiers:
     - **Level 1 (Tap):** Fast short-range arc slash (`0` MP).
     - **Level 2 (Hold >= 0.4s):** Elemental projectile beam / puzzle trigger (small MP cost).
     - **Level 3 (Hold >= 1.0s):** Wide high-impact elemental burst / storm (higher MP cost).
2. **Four Elemental Blades & Gated Progression:**
   - Every blade has both a combat role (elemental weaknesses/immunities on enemies/bosses) and an overworld/dungeon traversal or secret-unlock role:
     - **Wind (`wind`):** Shatters cracked masonry/sandstone walls at Charge Lv2+.
     - **Water (`water`):** Freezes flowing water/aqueduct tiles into walkable **ice bridges** at Charge Lv2+ (signature Crystalis traversal mechanic).
     - **Flame (`flame`):** Ignites unlit braziers/lanterns and burns thorny scrub.
     - **Resonance/Thunder (`resonance`):** Activates bronze tuning chimes and shatters elemental lock barriers at Charge Lv2+.
3. **RPG Progression, Economy & State Disc

---
### SKILL: debugging
---
name: gamejinn-debugging
description: Reduce the issue to a deterministic replay.
---

Reduce the issue to a deterministic replay. Trace state before and after each event, including multiple events in one tick and the exact cooldown boundary. Fix the narrowest state update that resolves the cause and replay both sides of the boundary.

---
### SKILL: engine_architecture
---
name: gamejinn-engine-architecture
description: Trace each tick from input through simulation, collision, event commit, and rendering.
---

Trace each tick from input through simulation, collision, event commit, and rendering. Identify persistent state separately from transient state. For room wiring, check the graph, then replay the intended completion and an attempted entry before the prerequisite is met. Verify reload and return paths.

---
### SKILL: game_design_humanities
---
name: gamejinn-game-design-humanities
description: Name who is affected and trace a rule through the incentives at the table or in play.
---

Name who is affected and trace a rule through the incentives at the table or in play. State an interpretation of what the rule rewards, then propose one counterfactual rule and its tradeoff. Define an observation a playtester could record and consider how stakeholders might read the same mechanic differently.

---
### SKILL: game_design_math
---
name: gamejinn-game-design-math
description: Write the state or random process explicitly.
---

Write the state or random process explicitly. Use exact rational arithmetic for weighted draws and expectations. Check endpoints and distinguish an expected value from the chance of at least one success. When designing an economy, sanity-check both typical and unlucky outcomes.

---
### SKILL: game_writing
---
name: gamejinn-game-writing
description: Work from one bounded encounter card.
---

Work from one bounded encounter card. Keep speaker, props, current state and reachable room IDs consistent. Make choices visibly distinct, with different reactions and explicit state changes. Follow both branches and check that each destination exists. For SweepWeave export, validate the active spool and reaction targets.

---
### SKILL: inductive_autoresearch_loop
---
name: inductive-autoresearch-loop
description: Protocol for autonomous sequential game authoring, verification, rollback, and dependency-preserving memory compaction across overnight cycles.
---

# Inductive Autoresearch Game-Dev Protocol

## Cycle Execution Rules
1. **Start From Observed Workspace & Benchmark Receipts — Never Assume Code Exists:**
   - Inspect the compact **RQ-23 Design Notebook Certificate** (list of existing workspace files, current benchmark scores per track, exact failing checks, and prior rejected attempts).
2. **Strict Structured Action Format:**
   - For **LudoJinn Contract Tasks** (`art_assets`, `character_design`, `game_writing`, `game_design_humanities`, `game_design_math`, `debugging`, `performance`): output ONLY the single exact JSON object matching the required top-level fields in **natural causal key order** (cause before effect — e.g. `charm_probability` before `at_least_one`, `p95_us` before `over_budget`).
   - For **Inductive Code & World Authoring Tasks** (`index.html`, `src/*.js`, `data/world_rooms.json`): output a one-line `HYPOTHESIS: ...` header followed by exact raw file blocks (zero JSON escaping needed!):
     ```text
     HYPOTHESIS: concise statement of what this change builds or fixes and which benchmark check it improves
     === FILE: relative/path/inside/workspace ===
     <complete raw file contents>
     === END FILE ===
     ```
     (Alternatively, valid JSON `{"hypothesis": "...", "files": [{"path": "...", "content": "..."}]}` is also accepted.)
3. **Verify Before Keeping (Zero Regression Discipline):**
   - Every p

---
### SKILL: islamic_golden_age_themes
---
name: islamic-golden-age-themes
description: Ground art direction, architecture, sound, and narrative respectfully in authentic Islamic Golden Age craft, scholarship, and ethics.
---

# Islamic Golden Age Craft & Ethical Worldbuilding Skill

## Aesthetic & Cultural Pillars
1. **Sacred Geometry & Aniconic Visual Direction:**
   - Draw architectural beauty from **Andalusian, Abbasid, and Maghrebi Golden Age** craft:
     - 8-fold and 12-fold *girih* geometric tile inlays on courtyards and sanctums.
     - Authentic *zellige* tilework palette: deep lapis cobalt (`#10203a`, `#22559c`), turquoise (`#2eb8a6`), burnished brass/gold (`#e6b85c`), warm limestone/ivory (`#f5ebd6`), sandstone ochre (`#c79a63`), emerald (`#39a86b`).
     - Architectural landmarks: *qanat* subterranean aqueducts, *astrolabe* observatories, pierced brass *qandil* lanterns, *charbagh* four-channel gardens, *caravanserai* courtyards, and *Bayt al-Hikma* reading archives.
2. **Authentic Ethical & Narrative Grounding:**
   - Center quests, NPC dilemmas (SweepWeave branching encounters), and humanities readings around real classical Islamic ethical concepts without caricature or preachiness:
     - ***Amanah*** (trustworthy stewardship of shared water, light, and knowledge),
     - ***Shura*** (mutual consultation with local artisans, engineers, and elders),
     - ***Ilm*** (patient scientific inquiry, calibration, and manuscript preservation),
     - ***Mizan*** (fair weights, acoustic/elemental balance, proportion),
     - ***Adab*** & ***Diyafa*** (courtesy, hospitality, and care for travelers).
   - G

---
### SKILL: performance
---
name: gamejinn-performance
description: Keep timings in the units specified by the brief.
---

Keep timings in the units specified by the brief. Separate subsystem work from measured frame time. Compute tail latency with the specified estimator, identify the largest cost center, and compare the tail with the frame budget. In a game project, report the scene and workload used for profiling.

---
### SKILL: zelda_secrets_craft
---
name: zelda-secrets-craft
description: Inductively design fair, discoverable, non-softlocking Zelda-style overworld and dungeon secrets with visual/audio tells and formal reachability proofs.
---

# Zelda-Style Secrets Craft Skill

## Design Rules for Fair Exploration Secrets
1. **Never Arbitrary — Always Telegraphed:**
   - Every secret MUST provide a subtle diegetic tell so observant players feel clever rather than guessing blindly:
     - **Cracked Walls (`C`):** Distinct hairline fissure drawn on masonry; breaks under Wind Charge Lv2+.
     - **Pushable Plinths & Floor Rosettes (`R`):** Distinct geometric mosaic block near an inlaid floor rosette; pushing the block onto the rosette chimes and reveals a hidden chest or door.
     - **Unlit Courtyard Braziers:** Symmetrical unlit bronze braziers in a room; lighting all braziers with the Flame blade unlocks a secret vault.
     - **Water Chasm Ice Bridges (`~` -> `I`):** Visible alcove or island across flowing water; Water blade Charge Lv2+ freezes stepping tiles across.
     - **False Illusion Walls (`F`):** Subtle shimmering border or scholar dialogue hint marking a walkable secret alcove.
     - **Harmonic Chimes:** Bronze acoustic tuning pillars triggered by the Resonance blade to unseal hidden chambers.
   - **Astrolabe Secret-Chime Compass:** Display a subtle HUD indicator and soft audio ping when entering a room that still contains an undiscovered secret.
2. **Formal Verifiability & Zero Softlocks:**
   - Every secret declared in `data/world_rooms.json` MUST specify `id`, `kind`, `requiresBlade`, `requiresLevel`
