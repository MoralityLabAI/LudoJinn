"""QG-04: Instrumented LoopedAgonistStudent & AMD XDNA2 NPU Escalation Controller."""
from .agonist_instrumented import (
    ACTIONS,
    CONTRACT_KINDS,
    FEAT_DIM,
    GENRES,
    InstrumentedLoopedAgonist,
    extract_qg_features,
    verify_xdna2_npu_parity,
)
from .qg04_npu_router import train_and_evaluate_qg04

__all__ = [
    "ACTIONS",
    "CONTRACT_KINDS",
    "FEAT_DIM",
    "GENRES",
    "InstrumentedLoopedAgonist",
    "extract_qg_features",
    "verify_xdna2_npu_parity",
    "train_and_evaluate_qg04",
]
