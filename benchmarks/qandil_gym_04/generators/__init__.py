"""Fresh independent 64/16/64 task suite (IID + harder dungeons + unseen-composition splits)."""
from .fresh_suite import (
    ALL_GENRES_04,
    IID_GENRES,
    SPLIT_COUNTS_04,
    build_qg04_splits,
    expand_qg04_contracts,
    generate_qg04_task,
)

__all__ = [
    "ALL_GENRES_04",
    "IID_GENRES",
    "SPLIT_COUNTS_04",
    "build_qg04_splits",
    "expand_qg04_contracts",
    "generate_qg04_task",
]
