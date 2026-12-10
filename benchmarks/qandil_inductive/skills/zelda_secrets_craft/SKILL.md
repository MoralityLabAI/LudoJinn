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
   - Every secret declared in `data/world_rooms.json` MUST specify `id`, `kind`, `requiresBlade`, `requiresLevel`, and `label`.
   - Every room exit MUST connect bidirectionally to an existing room and land on a walkable tile (never `#`, `~`, `C`, or `G`).
   - Verify **both sides of progression gating**:
     - **Reachability:** Starting with `["wind"]`, every room, every blade (`wind`, `water`, `flame`, `resonance`), every boss, and every secret is reachable without softlocks.
     - **Locked-Gate Regression:** Secrets and gates requiring `water`, `flame`, or `resonance` MUST remain unsolvable prior to acquiring that prerequisite blade.
