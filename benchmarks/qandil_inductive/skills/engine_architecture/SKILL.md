---
name: gamejinn-engine-architecture
description: Trace each tick from input through simulation, collision, event commit, and rendering.
---

Trace each tick from input through simulation, collision, event commit, and rendering. Identify persistent state separately from transient state. For room wiring, check the graph, then replay the intended completion and an attempted entry before the prerequisite is met. Verify reload and return paths.
