"""Prospective NEON-LUDO-01 world splits and historical exposure classification.

Preserves all original LudoJinn splits and score definitions untouched.
Explicitly classifies historical `test` and `routing_test` splits as exposed
evaluation data, and supplies strictly disjoint prospective `neon_dev` (6 worlds,
54 cases) and `neon_confirm` (6 worlds, 54 cases) populations.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json

from .data import ROOTS, TRACKS, make_cases, world_cases

SPLIT_CLASSIFICATION = {
    "train": "training_original",
    "dev": "development_original",
    "test": "exposed_historical_eval",
    "routing_test": "exposed_historical_eval",
    "neon_dev": "prospective_development",
    "neon_confirm": "prospective_confirmation_sealed",
}

NEON_ROOTS = {
    "neon_dev": (
        ("Cinderbay", "Oren", "lighthouse tender", "brass lens", "sailors", "harbor masters", "dense fog"),
        ("Mossgate", "Bram", "herbalist", "mortar pestle", "foragers", "apothecaries", "blight spread"),
        ("Frostmill", "Vina", "ice cutter", "iron tongs", "cellar keepers", "brewers", "an early thaw"),
        ("Loomhaven", "Tesk", "net knitter", "bone needle", "boat crews", "rope factors", "snagged channels"),
        ("Quarryford", "Sera", "stone mason", "plumb bob", "wall builders", "cartwrights", "heavy rains"),
        ("Bramblewick", "Dain", "beekeeper", "smoker tin", "orchard hands", "wax chandlers", "late swarms"),
    ),
    "neon_confirm": (
        ("Siltreach", "Kova", "dredge pilot", "sounding lead", "barge crews", "wharf clerks", "silted locks"),
        ("Thornwell", "Mirel", "well digger", "copper dipper", "crofters", "livestock drovers", "low aquifers"),
        ("Galewatch", "Nolan", "kite signaler", "wind vane", "ridge herders", "pass wardens", "high gales"),
        ("Emberford", "Rhea", "charcoal burner", "ash rake", "smiths", "woodcutters", "timber quotas"),
        ("Tarnhollow", "Cale", "peat cutter", "turf spade", "hearth keepers", "tanners", "wet autumn"),
        ("Chalkspire", "Yara", "lime burner", "kiln poker", "plasterers", "quarrymen", "crumbling ledges"),
    ),
}


def all_split_names():
    return tuple(SPLIT_CLASSIFICATION)


def make_neon_cases(split: str, *, allow_confirm: bool = False):
    """Yield Case objects for original or prospective NEON-LUDO-01 splits."""
    if split in ROOTS:
        yield from make_cases(split)
        return
    if split == "neon_confirm" and not allow_confirm:
        raise PermissionError(
            "Prospective confirmation split `neon_confirm` is sealed; pass allow_confirm=True only for frozen final evaluation."
        )
    if split not in NEON_ROOTS:
        raise ValueError(f"Unknown split: {split}")
    for world in NEON_ROOTS[split]:
        yield from world_cases(split, 0, world)


def neon_manifest(*, include_confirm_hashes: bool = True) -> dict:
    """Return split provenance manifest separating original, exposed, and prospective splits."""
    out = {}
    for split, classification in SPLIT_CLASSIFICATION.items():
        if split in ROOTS:
            cases = list(make_cases(split))
        elif split == "neon_dev":
            cases = list(make_neon_cases("neon_dev"))
        else:
            cases = list(make_neon_cases("neon_confirm", allow_confirm=True))
        raw = json.dumps(
            [asdict(c) for c in cases], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        out[split] = {
            "classification": classification,
            "roots": sorted({c.root for c in cases}),
            "root_count": len({c.root for c in cases}),
            "cases": len(cases),
            "sha256": sha256(raw).hexdigest() if (split != "neon_confirm" or include_confirm_hashes) else "sealed",
        }
    # Assert zero root overlap across all splits
    seen = {}
    for split, info in out.items():
        for root in info["roots"]:
            if root in seen:
                raise AssertionError(f"Root collision: {root} in {seen[root]} and {split}")
            seen[root] = split
    return out
