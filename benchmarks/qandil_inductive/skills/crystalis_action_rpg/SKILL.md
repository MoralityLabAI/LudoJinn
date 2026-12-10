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
3. **RPG Progression, Economy & State Discipline:**
   - Maintain HP, Max HP, MP (with gentle regeneration or restorative fountains), XP, Level, currency (Dinars), equipped blade, unlocked blades, seals, and discovered secrets.
   - Separate **persistent state** (serializable cleanly to `localStorage` for exact save/load round-trips) from **transient state** (projectiles, particles, slash timers, hit-flash).
   - Enforce exact deterministic contact cooldowns: write cooldown on `accepted_contact`, block damage strictly when `frame < ready` (`frame_lt_ready`).
4. **No Pre-Built Engine Assumptions:**
   - You author `index.html`, `src/*.js`, and `data/*.json` cleanly from scratch inside `workspace/` with zero external build tools or CDN dependencies so the game boots directly over local HTTP in a standard browser.
