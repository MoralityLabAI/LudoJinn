"""Phase C: Recurrent BPD Skill Geometry, Rank Sweep (1–32), Recurrent Update Module & EvalMath Preflight."""
from .recurrent_skill_geometry import (
    RecurrentSkillUpdateModule,
    EqualParamOrdinaryAdapter,
    run_phase_c_bpd_geometry,
)

__all__ = [
    "RecurrentSkillUpdateModule",
    "EqualParamOrdinaryAdapter",
    "run_phase_c_bpd_geometry",
]
