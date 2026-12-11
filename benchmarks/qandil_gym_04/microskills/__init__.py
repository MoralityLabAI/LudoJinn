"""Phase B & G: Modular MicroSkill Adapter Zoo (1K–64K params) and AMD XDNA2 NPU MicroSkill Parity."""
from .zoo import (
    BUDGET_SPECS,
    SKILL_NAMES,
    SKILL_OPERATORS,
    MicroSkillModule,
    SharedMultiSkillAdapter,
    CompositionalSkillRouter,
    extract_skill_features,
    run_phase_a_pilot,
    train_and_benchmark_microskill_zoo,
)
from .npu_microskill import benchmark_microskill_on_xdna2_npu

__all__ = [
    "BUDGET_SPECS",
    "SKILL_NAMES",
    "SKILL_OPERATORS",
    "MicroSkillModule",
    "SharedMultiSkillAdapter",
    "CompositionalSkillRouter",
    "extract_skill_features",
    "run_phase_a_pilot",
    "train_and_benchmark_microskill_zoo",
    "benchmark_microskill_on_xdna2_npu",
]
