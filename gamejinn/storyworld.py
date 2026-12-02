"""Export verified GameJinn encounter cards to the GPTStoryworld SweepWeave format."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .verify import assess


def pointer(kind, value):
    return {"script_element_type": "Pointer", "pointer_type": f"{kind} Constant", "value": value}


def export_case(case, output):
    if case.verifier != "encounter" or not assess(case, json.dumps(output))["pass"]:
        raise ValueError("A passing encounter artifact is required")
    start = "page_handoff"
    spool = "spool_gamejinn"
    pages, options = [], []
    for number, choice in enumerate(output["options"], start=1):
        room = choice["next_room"]
        target = f"page_{room}"
        change = {"effect_type": "Bounded Number Effect",
                  "Set": {"pointer_type": "Bounded Number Pointer", "script_element_type": "Pointer",
                          "character": "char_player", "keyring": ["trust"], "coefficient": 1},
                  "to": pointer("Bounded Number", choice["trust_delta"])}
        options.append({
            "id": f"option_{number}", "text_script": pointer("String", choice["label"]),
            "visibility_script": pointer("Boolean", True), "performability_script": pointer("Boolean", True),
            "reactions": [{
                "id": f"reaction_{number}", "text_script": pointer("String", choice["reaction"]),
                "consequence_id": target, "after_effects": [change],
                "desirability_script": pointer("Bounded Number", 1),
            }],
        })
        pages.append((target, room.title(), f"You reach the {room}.", []))
    pages.insert(0, (start, "The handoff", output["line"], options))
    return {
        "IFID": f"SW-GAMEJINN-{case.id.upper()}",
        "storyworld_title": f"{case.root} handoff",
        "storyworld_author": "GameJinn",
        "sweepweave_version": "0.1.9",
        "about_text": pointer("String", case.brief),
        "css_theme": "dark", "debug_mode": False, "display_mode": 1,
        "creation_time": 0, "modified_time": 0, "language": "en",
        "characters": [
            {"id": "char_player", "name": "Player", "bnumber_properties": {"trust": 0}},
            {"id": "char_guide", "name": output["speaker"], "bnumber_properties": {"trust": 0}},
        ],
        "authored_properties": [{"id": "trust", "property_name": "Trust",
                                 "property_type": "bounded number", "default_value": 0}],
        "spools": [{"id": spool, "spool_name": "The handoff", "spool_type": "General",
                    "creation_index": 0, "starts_active": True, "creation_time": 0,
                    "modified_time": 0, "encounters": [row[0] for row in pages]}],
        "encounters": [{
            "id": page, "title": title, "text_script": pointer("String", line),
            "connected_spools": [spool], "characters_present": ["char_player", "char_guide"],
            "earliest_turn": int(page != start), "latest_turn": int(page != start),
            "acceptability_script": pointer("Boolean", True),
            "desirability_script": pointer("Bounded Number", 0), "options": choices,
            "creation_index": index, "creation_time": 0, "modified_time": 0,
        } for index, (page, title, line, choices) in enumerate(pages)],
        "unique_id_seeds": {"character": 2, "spool": 1, "encounter": 3,
                            "option": 2, "reaction": 2, "authored_property": 1},
    }


def verify_and_convert(repo, path):
    scripts = repo / "codex-skills" / "storyworld-building" / "scripts"
    tools = {name: scripts / name for name in ("sweepweave_validator.py", "json_to_swmd.py")}
    validator, converter = tools.values()
    target = path.with_suffix(".swmd.min.md")
    subprocess.run([sys.executable, str(validator), "validate", str(path)], check=True)
    subprocess.run([sys.executable, str(converter), str(path), str(target), "--mode", "minified"], check=True)
    return {"swmd": str(target), "upstream_sha256": {
        name: hashlib.sha256(script.read_bytes()).hexdigest() for name, script in tools.items()
    }}
