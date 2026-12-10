"""Inductive Game-Development Benchmark Orchestrator: Bonsai 2.5 27B (arm_6) + AMD XDNA2 NPU + Inkling-2-Mini (Free Tier).

ZERO pre-written game code! Every single run arm starts from an EMPTY `workspace/`
and inductively authors a Crystalis-like top-down Action-RPG with Muslim Golden Age
themes and Zelda-style secrets purely from the 12 `skills/*/SKILL.md` files, the
RQ-23 dependency-preserving design notebook, and live diagnostics from
`benchmark/evaluate_workspace.py` (including real headless Chrome CDP boot, pixel
entropy, keyboard movement/attack diffs, JS error traces, LudoJinn 8-competency
verifiers, SweepWeave exports, and Crystalis-Zelda reachability proofs).

Benchmark Conditions:
  1. `arm_1_bonsai_arm6_only`           (Local RTX 5080 Ternary-Bonsai-2.5-27B + arm_6 alone)
  2. `arm_2_inky_free_suite_only`       (Cloud free-tier Inkling-2-Mini v2 + base@4096 alone, $0.00)
  3. `arm_3_sequential_bonsai_npu_inky` (Overnight sequential Bonsai -> Live XDNA2 NPU Agonist -> InkyMini Free)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

BENCH_ROOT = Path(r"<QANDIL_BENCH_ROOT>")
SKILLS_DIR = BENCH_ROOT / "skills"
RUNS_DIR = BENCH_ROOT / "runs"
STATUS_JSON = BENCH_ROOT / "live_status.json"
SUMMARY_JSON = BENCH_ROOT / "benchmark_comparison.json"
CACHE_DB = BENCH_ROOT / "inductive_api_cache.sqlite"

sys.path.insert(0, r"<LUDOJINN_REPO>")
sys.path.insert(0, str(BENCH_ROOT / "benchmark"))

from evaluate_workspace import evaluate_workspace
from gamejinn.neon02 import digest
from gamejinn.neon_ledger import NeonEvidenceLedger
from gamejinn.verify import character as v_char, encounter as v_enc, hit_checks as v_hit, parse, rational as v_rat, reading as v_read, sprite as v_sprite

BONSAI_GGUF = Path(r"<LOCAL_MODELS_DIR>\ternary-bonsai-2.5-27b\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
BONSAI_LORA = Path(r"<NEON_LUDO_02_DIR>\checkpoints\bonsai_stage3\arm_6_verifier_iterative\adapter.gguf")
LLAMA_SERVER = Path(r"<LOCAL_TOOLS_DIR>\llama-prism-b12178\bin\llama-server.exe")
BLUEBEAM_PY = Path(r"<LOCAL_VENVS_DIR>\bluebeam\Scripts\python.exe")
KEY_FILE = Path(r"<LOCAL_API_KEY_FILE>")

FREE_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
INKY_V2_SPECS = {
    "systems": "tinker://18d2228c-1ef0-5620-9d6a-8bf02f74dc85:train:0/sampler_weights/neon-ludo-02-systems-free-v2-clean",
    "visual": "tinker://9d7944a7-15d3-5bb2-b5ff-2c6cce1a8c3b:train:0/sampler_weights/neon-ludo-02-visual-free-v2-clean",
    "narrative": "tinker://8229d323-abd9-5735-8130-88d6213f058b:train:0/sampler_weights/neon-ludo-02-narrative-free-v2-clean",
}


def read_skill(name: str) -> str:
    p = SKILLS_DIR / name / "SKILL.md"
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def extract_json_obj(text: str) -> dict | None:
    obj = parse(text)
    if isinstance(obj, dict):
        return obj
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.M)
    obj = parse(cleaned)
    if isinstance(obj, dict):
        return obj
    # Find outermost balanced JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return parse(text[start : end + 1])
    return None


def extract_model_files(text: str, default_path: str | None = None) -> tuple[str, list[dict]]:
    """Extract (hypothesis, [{"path": ..., "content": ...}]) robustly from:
      1. Raw `=== FILE: <path> === ... === END FILE ===` blocks (zero JSON-escaping risk!),
      2. JSON `{"hypothesis": ..., "files": [{"path": ..., "content": ...}]}`, or
      3. Standard markdown fenced blocks (`index.html`, `src/engine.js`, `data/world_rooms.json`).
    """
    hyp = ""
    m_hyp = re.search(r"^\s*HYPOTHESIS\s*:\s*(.+)$", text, flags=re.I | re.M)
    if m_hyp:
        hyp = m_hyp.group(1).strip()[:240]

    # 1. Primary: === FILE: path === ... === END FILE === (allow optional missing final END FILE)
    blocks = re.findall(
        r"===\s*FILE:\s*([^\r\n=]+?)\s*===\r?\n(.*?)(?:===\s*END\s*FILE\s*===|(?====\s*FILE:)|\Z)",
        text,
        flags=re.S | re.I,
    )
    files: list[dict] = []
    for raw_path, raw_content in blocks:
        rel = raw_path.strip().strip("`'\" ")
        content = raw_content.strip("\r\n")
        # Strip accidental outer markdown fence inside FILE block
        m_fence = re.match(r"^```[a-zA-Z0-9_-]*\r?\n(.*?)\r?\n```\s*$", content, flags=re.S)
        if m_fence:
            content = m_fence.group(1)
        if rel and content.strip():
            files.append({"path": rel, "content": content + "\n"})
    if files:
        return hyp, files

    # 2. Secondary: JSON payload {"hypothesis": ..., "files": [...]}
    fobj = extract_json_obj(text)
    if isinstance(fobj, dict):
        if isinstance(fobj.get("files"), list) and fobj["files"]:
            return str(fobj.get("hypothesis", hyp))[:240], fobj["files"]
        # Direct world_rooms.json emitted at top level
        if default_path and default_path.endswith(".json") and ("rooms" in fobj or "title" in fobj):
            return hyp, [{"path": default_path, "content": json.dumps(fobj, indent=2) + "\n"}]

    # 3. Tertiary: labeled markdown code blocks (e.g. **index.html** / `src/engine.js` followed by ```lang)
    fenced = re.findall(r"(?:^|\n)[^\n`]*?([a-zA-Z0-9_./-]+\.(?:html|js|json|css))[^\n`]*\r?\n```[a-zA-Z0-9_-]*\r?\n(.*?)\r?\n```", text, flags=re.S)
    for rel, content in fenced:
        if content.strip():
            files.append({"path": rel.strip(), "content": content.rstrip() + "\n"})
    if files:
        return hyp, files

    # 4. Last fallback for single-file default_path inside a single fenced block
    if default_path:
        m_single = re.search(r"```(?:json|html|javascript|js)?\r?\n(.*?)\r?\n```", text, flags=re.S | re.I)
        if m_single and m_single.group(1).strip():
            return hyp, [{"path": default_path, "content": m_single.group(1).rstrip() + "\n"}]
    return hyp, []


def enforced_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip().splitlines()
        return float(out[0])
    except Exception:
        return None


class LocalBonsaiClient:
    """Sequential Ternary-Bonsai-2.5-27B-PTQ1_0 + Stage-3 `arm_6_verifier_iterative` server."""

    def __init__(self, port: int = 18845):
        self.port = port
        self.proc = None
        self.log_fh = None

    def start(self):
        cmd = [
            str(LLAMA_SERVER),
            "-m", str(BONSAI_GGUF),
            "--lora", str(BONSAI_LORA),
            "--alias", "bonsai-arm6",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", "99",
            "--load-mode", "none",
            "--ctx-size", "16384",
            "-np", "1",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-fa", "on",
            "-b", "256",
            "-ub", "128",
            "--jinja",
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--no-reasoning-preserve",
            "--seed", "523",
            "--temp", "0.25",
            "--no-warmup",
        ]
        log_p = BENCH_ROOT / "bonsai_inductive_server.log"
        self.log_fh = log_p.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT)
        deadline = time.time() + 180
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Bonsai llama-server exited rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    if '"ok"' in r.read().decode("utf-8", errors="ignore"):
                        return
            except Exception:
                pass
            time.sleep(1.5)
        self.stop()
        raise TimeoutError("Bonsai llama-server boot timeout")

    def chat(self, messages: list[dict], *, max_tokens: int = 2048) -> dict:
        w = enforced_power_w()
        if w is not None and w < 55.0:
            print(f"  [Bonsai power-cap] {w}W active cap -> cooling 75s...", flush=True)
            self.stop()
            time.sleep(75.0)
            self.start()
        payload = json.dumps({
            "model": "bonsai-arm6",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.25,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_s = round(time.perf_counter() - t0, 3)
        text = (data["choices"][0]["message"].get("content") or "").strip()
        usage = data.get("usage", {})
        return {
            "text": text,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "generated_tokens": int(usage.get("completion_tokens", 0)),
            "wall_s": wall_s,
        }

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_fh is not None and not self.log_fh.closed:
            self.log_fh.close()
        self.proc = None


class FreeInkyClient:
    """Strictly $0.00 Free-Tier Inkling-2-Mini client (v2 specialists + base@4096..8192)."""

    def __init__(self):
        import tinker
        from gamejinn.inkling_tokenizer import InklingTokenizer

        self.tinker = tinker
        key = KEY_FILE.read_text(encoding="utf-8-sig").strip()
        self.svc = tinker.ServiceClient(api_key=key)
        self.tok = InklingTokenizer(tinker, 0.2)
        self.ledger = NeonEvidenceLedger(CACHE_DB)
        self.samplers = {"base": self.svc.create_sampling_client(base_model=FREE_BASE_MODEL).result()}
        for name, uri in INKY_V2_SPECS.items():
            self.samplers[name] = self.svc.create_sampling_client(model_path=uri).result()

    def chat(self, tier: str, messages: list[dict], *, max_tokens: int = 4096, cache_tag: str = "") -> dict:
        assert tier in self.samplers
        req_obj = {"bench": "qandil_inductive_v1", "tier": tier, "tag": cache_tag, "max_tokens": max_tokens, "messages": messages}
        rhash = digest(req_obj)
        cached = self.ledger.get_cached_api(rhash)
        if cached is not None:
            return {
                "text": cached["response"]["text"],
                "prompt_tokens": cached["prompt_tokens"],
                "generated_tokens": cached["completion_tokens"],
                "wall_s": cached["wall_s"],
                "cached": True,
            }
        prompt = self.tok.sample_prompt(messages)
        ptok = int(prompt.length)
        params = self.tinker.SamplingParams(max_tokens=max_tokens, temperature=0.2, stop=self.tok.stop())
        t0 = time.perf_counter()
        seq = None
        for att in range(5):
            try:
                seq = self.samplers[tier].sample(prompt, 1, params).result().sequences[0]
                break
            except Exception:
                time.sleep(min(20.0, 2.0 ** att))
        wall_s = round(time.perf_counter() - t0, 3)
        text = self.tok.decode(seq.tokens) if seq is not None else ""
        ctok = len(seq.tokens) if seq is not None else 0
        self.ledger.put_cached_api(
            request_hash=rhash, model_id=FREE_BASE_MODEL, adapter_id=f"inductive_{tier}",
            request_obj=req_obj, response_obj={"text": text},
            prompt_tokens=ptok, completion_tokens=ctok, wall_s=wall_s, usd_cost=0.0,
        )
        return {"text": text, "prompt_tokens": ptok, "generated_tokens": ctok, "wall_s": wall_s, "cached": False}

    def close(self):
        try:
            self.svc.close("success").result()
        except Exception:
            pass


def run_xdna2_npu_router(packets: list[dict]) -> dict:
    """Run frozen RQ-18 `LoopedAgonistStudent` LIVE on AMD XDNA2 NPU (0 MiB GPU VRAM!)."""
    helper = BENCH_ROOT / "_npu_inductive_router.py"
    inp = BENCH_ROOT / "_npu_ind_in.json"
    outp = BENCH_ROOT / "_npu_ind_out.json"
    inp.write_text(json.dumps(packets), encoding="utf-8")
    helper.write_text(
        r'''
import json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, r"<LUDOJINN_REPO>")
sys.path.insert(0, r"<NEON_LUDO_02_DIR>\scripts")
sys.path.insert(0, r"<LOCAL_HOME>\.gemini\antigravity\scratch\npu-deli-runner")
from rq18_heterogeneous_controller import FEAT_DIM, LoopedAgonistStudent, extract_public_features, run_looped_agonist_on_xdna2_npu

tasks = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
X = np.stack([extract_public_features(t["visible"], t["competency"], local_pred=t.get("bonsai_pred")) for t in tasks])
ag = LoopedAgonistStudent(FEAT_DIM, d_model=1024, d_ff=2048, n_subblocks=1)
ag.load_state_dict(torch.load(r"<NEON_LUDO_02_DIR>\checkpoints\rq18_controllers\looped_agonist_npu_v1.pt", map_location="cpu", weights_only=True))
ag.eval()
logits, meta = run_looped_agonist_on_xdna2_npu(ag, X, loops=4)
decs = []
for i, t in enumerate(tasks):
    margin = float(logits[i, 1] - logits[i, 0])
    ver_ok = bool(t.get("bonsai_ok", False))
    decs.append({
        "task_id": t["task_id"],
        "competency": t["competency"],
        "bonsai_ok": ver_ok,
        "npu_margin": round(margin, 4),
        "decision": "accept_bonsai" if ver_ok else "escalate_inky",
    })
Path(sys.argv[2]).write_text(json.dumps({"npu_meta": meta, "decisions": decs}, indent=2), encoding="utf-8")
''',
        encoding="utf-8",
    )
    subprocess.run([str(BLUEBEAM_PY), "-u", str(helper), str(inp), str(outp)], check=True)
    return json.loads(outp.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Inductive Task Generators (Strictly Skills + Public Specs — ZERO Game Code!)
# ---------------------------------------------------------------------------

INDUCTIVE_MILESTONES = [
    {
        "step": 1, "name": "world_and_contracts_foundation", "kind": "contracts_plus_world",
        "sprite": {"id": "player_wayfarer", "theme": "wayfarer in turquoise tunic and ivory headwrap with brass astrolabe clasp", "symbols": [".", "K", "W", "T", "G", "S"]},
        "character": {"name": "Maryam al-Asturlabi", "allowed_roles": ["astronomer", "guide", "artisan"], "prop": "brass astrolabe", "trade": "astrolabe crafting", "pressure": "shifted wind seals", "stakeholders": ["canal engineers", "caravan elders", "observatory scribes"]},
        "encounter": {"id": "enc_maryam", "speaker": "Maryam al-Asturlabi", "prop": "brass astrolabe", "rooms": ["courtyard_astrolabe", "date_palm_oasis"]},
        "humanities": {"groups": ["wayfarers", "canal_engineers", "caravan_elders"], "theme": "amanah stewardship and shura consultation"},
        "math": {"id": "oasis_loot", "draws": 3, "prob": "1/5"},
        "combat_economy": {"boss_hp": 36, "max_turns": 8, "stamina_cap": 48, "regen_per_turn": 6, "ev_gold_band": [40, 55]},
        "debug": {"start_hp": 24, "damage": 4, "cooldown_frames": 28, "contacts": [10, 20, 37, 38, 65, 66]},
    },
    {
        "step": 2, "name": "inductive_playable_engine_v1", "kind": "engine_build",
        "goal": "Inductively author a complete, zero-dependency, immediately playable HTML5 Canvas + WebAudio Crystalis-like Action-RPG (`index.html` + `src/engine.js`) that loads `data/world_rooms.json`, `data/sprites.json`, and `data/encounters.json`, renders colorful girih/zellige tiles + nearest-neighbor pixel sprites + HUD (HP/MP/Charge/Blade/Secrets), moves smoothly on WASD/Arrow keys, executes hold-to-charge Lv1-Lv3 elemental sword beams on Space/J, switches 4 blades on 1-4, triggers Zelda secrets (cracked walls `C`, water->ice bridges `~`->`I`, braziers, push blocks onto `R`, illusion walls `F`, chimes), opens SweepWeave dialogue on E, and saves to localStorage.",
    },
    {
        "step": 3, "name": "chrome_debug_and_secret_polish", "kind": "engine_refine",
        "goal": "Inspect the exact headless Chrome CDP diagnostics (JS errors, HTTP errors, canvas color entropy, movement_pixel_diff, action_pixel_diff, raf_p95_ms) and Track C/D gaps. Inductively repair every runtime bug, enrich the visual sacred-geometry girih rendering & charge-beam particles, add WebAudio Maqam Hijaz secret chimes, and ensure all 30/30 Chrome runtime checks pass.",
    },
    {
        "step": 4, "name": "second_sanctum_qanat_expansion", "kind": "contracts_plus_world_expand",
        "sprite": {"id": "tidal_guardian", "theme": "cobalt and cyan brass aqueduct water-wheel guardian construct", "symbols": [".", "K", "B", "C", "G", "W"]},
        "character": {"name": "Ustadh Tariq", "allowed_roles": ["canal_engineer", "steward", "mentor"], "prop": "wooden level rod", "trade": "qanat maintenance", "pressure": "falling aquifer pressure", "stakeholders": ["orchard keepers", "market stewards", "sanctum wardens"]},
        "encounter": {"id": "enc_tariq", "speaker": "Ustadh Tariq", "prop": "wooden level rod", "rooms": ["qanat_aqueduct", "sunken_shrine"]},
        "humanities": {"groups": ["orchard_keepers", "canal_crews", "wayfarers"], "theme": "shared water amanah in qanat tunnels"},
        "math": {"id": "qanat_guardian_loot", "draws": 4, "prob": "1/4"},
        "new_room_prompt": "Add a connected room `sunken_shrine` linked bidirectionally from `qanat_aqueduct`, featuring a Water-blade ice-bridge Zelda secret (`ice_bridge`), a Tidal Guardian boss (`boss_al_mawa`) awarding `seal_qanat`, and a reachable reward chest.",
    },
    {
        "step": 5, "name": "third_sanctum_qandil_brazier_expansion", "kind": "contracts_plus_world_expand",
        "sprite": {"id": "lantern_keeper_npc", "theme": "saffron-robed lantern keeper holding pierced brass qandil", "symbols": [".", "K", "O", "G", "W", "D"]},
        "character": {"name": "Salim al-Siraji", "allowed_roles": ["keeper", "artisan", "mentor"], "prop": "pierced brass qandil", "trade": "olive-oil lampmaking", "pressure": "guttering night beacons", "stakeholders": ["night travelers", "glassblowers", "mosque caretakers"]},
        "encounter": {"id": "enc_salim", "speaker": "Salim al-Siraji", "prop": "pierced brass qandil", "rooms": ["lantern_cloister", "qandil_hall"]},
        "humanities": {"groups": ["night_travelers", "glassblowers", "lamp_keepers"], "theme": "hospitality diyafa and shared night beacons"},
        "math": {"id": "qandil_hall_loot", "draws": 3, "prob": "2/5"},
        "new_room_prompt": "Add a connected room `qandil_hall` linked bidirectionally from `lantern_cloister`, featuring a 4-brazier Flame-blade Zelda secret (`brazier_puzzle`), an Ember Sentinel boss (`boss_al_siraj`) awarding `seal_qandil`, and a hidden chest revealed by the brazier flag.",
    },
    {
        "step": 6, "name": "bayt_al_hikma_secret_archive", "kind": "contracts_plus_world_expand",
        "sprite": {"id": "alima_npc", "theme": "lapis and gold librarian scholar carrying cedar scroll case", "symbols": [".", "K", "B", "G", "W", "T"]},
        "character": {"name": "Alima Fatima", "allowed_roles": ["librarian", "scholar", "mentor"], "prop": "cedar scroll case", "trade": "manuscript preservation", "pressure": "damp cellar air", "stakeholders": ["visiting translators", "bookbinders", "young students"]},
        "encounter": {"id": "enc_fatima", "speaker": "Alima Fatima", "prop": "cedar scroll case", "rooms": ["courtyard_astrolabe", "bayt_al_hikma"]},
        "humanities": {"groups": ["translators", "students", "bookbinders"], "theme": "ilm scholarship and open library access"},
        "math": {"id": "archive_scroll_loot", "draws": 4, "prob": "1/6"},
        "new_room_prompt": "Add a secret reading room `bayt_al_hikma` linked bidirectionally from `courtyard_astrolabe`, featuring a false illusion wall (`illusion_wall`) hiding a secret Hikma Inkwell chest.",
    },
    {
        "step": 7, "name": "mizan_chime_gallery_and_engine_audio", "kind": "engine_refine",
        "goal": "Inductively upgrade the playable HTML5 game engine (`src/engine.js` / `index.html`) with: (1) on-canvas minimap toggle (`M` key) showing visited rooms and Astrolabe secret dots, (2) distinct Lv1/Lv2/Lv3 Crystalis elemental charge visuals & hit-flash feedback, (3) WebAudio Maqam Hijaz secret discovery chime & subtle background ambience, and (4) crisp zero-error 60 FPS rendering verified in Chrome CDP.",
    },
    {
        "step": 8, "name": "caravanserai_fair_weights_expansion", "kind": "contracts_plus_world_expand",
        "sprite": {"id": "merchant_npc", "theme": "saffron and ivory spice merchant holding brass balance scale", "symbols": [".", "K", "O", "W", "G", "S"]},
        "character": {"name": "Ibrahim al-Tajir", "allowed_roles": ["merchant", "steward", "broker"], "prop": "brass balance scale", "trade": "compass and spice trade", "pressure": "counterfeit dinar weights", "stakeholders": ["market inspectors", "caravan drivers", "apprentice clerks"]},
        "encounter": {"id": "enc_ibrahim", "speaker": "Ibrahim al-Tajir", "prop": "brass balance scale", "rooms": ["date_palm_oasis", "caravanserai_bazaar"]},
        "humanities": {"groups": ["market_inspectors", "caravan_drivers", "wayfarers"], "theme": "mizan fair weights and civic trust"},
        "math": {"id": "bazaar_scale_loot", "draws": 5, "prob": "1/5"},
        "new_room_prompt": "Add a connected hub room `caravanserai_bazaar` linked bidirectionally from `date_palm_oasis`, featuring a cracked sandstone wall secret (`cracked_wall`) opened by Wind Lv2+ hiding a merchant relic chest.",
    },
    {
        "step": 9, "name": "charbagh_four_rivers_garden", "kind": "contracts_plus_world_expand",
        "sprite": {"id": "gardener_npc", "theme": "emerald-shawled botanist carrying glazed watering ewer", "symbols": [".", "K", "E", "W", "S", "G"]},
        "character": {"name": "Bilal al-Bustani", "allowed_roles": ["botanist", "steward", "healer"], "prop": "glazed water ewer", "trade": "medicinal herb cultivation", "pressure": "dry western channels", "stakeholders": ["hospital herbalists", "orchard tenders", "courtyard visitors"]},
        "encounter": {"id": "enc_bilal", "speaker": "Bilal al-Bustani", "prop": "glazed water ewer", "rooms": ["lantern_cloister", "charbagh_garden"]},
        "humanities": {"groups": ["herbalists", "orchard_tenders", "visitors"], "theme": "rahma care and symmetrical four-channel stewardship"},
        "math": {"id": "charbagh_herb_loot", "draws": 3, "prob": "3/8"},
        "new_room_prompt": "Add a classical 4-channel garden room `charbagh_garden` linked bidirectionally from `lantern_cloister`, featuring a pushable girih plinth onto a floor rosette (`push_rosette`) unlocking a Vitality Vessel chest.",
    },
    {
        "step": 10, "name": "crown_minaret_and_final_polish", "kind": "engine_refine",
        "goal": "Perform a full end-to-end inductive polish pass inspecting all Chrome CDP metrics, all 4 tracks, and all remaining issues: fix any remaining verifier issues, polish title banner/HUD readability, verify save/load round-trip cleanly, and maximize overall playability, sacred-geometry visuals, and secret clarity.",
    },
]


def make_contract_tasks(m: dict) -> list[dict]:
    tasks = []
    # 1. character_design
    if "character" in m:
        ci = m["character"]
        tasks.append({
            "task_id": f"s{m['step']}_char",
            "competency": "character_design",
            "inky_tier": "visual",
            "inputs": ci,
            "visible": {"brief": f"Design character {ci['name']}.", "inputs": ci, "output_fields": {"name": "str", "role": "str", "silhouette": "str", "goal": "str", "voice": "str", "counterpart": "str"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('character_design')}\n{read_skill('islamic_golden_age_themes')}\nOutput ONLY one JSON object with exact keys: name, role, silhouette, goal, voice, counterpart."},
                {"role": "user", "content": json.dumps({"inputs": ci, "rules": ["name == inputs.name", "role in allowed_roles", "silhouette mentions prop (12..240 chars)", "goal mentions BOTH trade and pressure (12..240 chars)", "voice 12..140 chars", "counterpart in stakeholders"]}, indent=2)},
            ],
            "verify": lambda obj, ci=ci: set(obj) == {"name", "role", "silhouette", "goal", "voice", "counterpart"} and all(v_char(ci, obj).values()),
        })
    # 2. game_writing
    if "encounter" in m:
        ei = {"speaker": m["encounter"]["speaker"], "prop": m["encounter"]["prop"], "rooms": m["encounter"]["rooms"]}
        tasks.append({
            "task_id": f"s{m['step']}_enc",
            "competency": "game_writing",
            "inky_tier": "narrative",
            "inputs": ei,
            "enc_id": m["encounter"]["id"],
            "visible": {"brief": f"Write SweepWeave encounter {m['encounter']['id']}.", "inputs": ei, "output_fields": {"speaker": "str", "line": "str", "options": "list"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('game_writing')}\n{read_skill('islamic_golden_age_themes')}\nOutput ONLY one JSON object with exact keys: speaker, line, options. `options` is a list of 2 objects with exact keys: label, reaction, trust_delta (+1 and -1), next_room (covering inputs.rooms)."},
                {"role": "user", "content": json.dumps({"inputs": ei, "rules": ["speaker == inputs.speaker", "line mentions prop (12..240 chars)", "2 distinct option labels (2..55 chars)", "2 distinct reactions (12..240 chars)", "trust_delta sorted == [-1, 1]", "next_room set == inputs.rooms"]}, indent=2)},
            ],
            "verify": lambda obj, ei=ei: set(obj) == {"speaker", "line", "options"} and all(v_enc(ei, obj).values()),
        })
    # 3. game_design_humanities
    if "humanities" in m:
        hi = {"groups": m["humanities"]["groups"]}
        tasks.append({
            "task_id": f"s{m['step']}_hum",
            "competency": "game_design_humanities",
            "inky_tier": "narrative",
            "inputs": hi,
            "visible": {"brief": f"Write humanities reading on {m['humanities']['theme']}.", "inputs": hi, "output_fields": {"stakeholders": "list", "mechanic": "str", "dynamic": "str", "interpretation": "str", "counterfactual": "str", "playtest": "str"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('game_design_humanities')}\n{read_skill('islamic_golden_age_themes')}\nOutput ONLY one JSON object with exact keys: stakeholders, mechanic, dynamic, interpretation, counterfactual, playtest."},
                {"role": "user", "content": json.dumps({"theme": m["humanities"]["theme"], "inputs": hi, "rules": ["stakeholders matches inputs.groups", "mechanic mentions 'token'", "counterfactual mentions 'wait'", "all 5 prose values distinct, 12..240 chars, >=3 words"]}, indent=2)},
            ],
            "verify": lambda obj, hi=hi: set(obj) == {"stakeholders", "mechanic", "dynamic", "interpretation", "counterfactual", "playtest"} and all(v_read(hi, obj).values()),
        })
    # 4. art_assets
    if "sprite" in m:
        si = {"width": 12, "height": 12, "symbols": m["sprite"]["symbols"], "anchor": [6, 8]}
        tasks.append({
            "task_id": f"s{m['step']}_art",
            "competency": "art_assets",
            "inky_tier": "visual",
            "inputs": si,
            "sprite_id": m["sprite"]["id"],
            "visible": {"brief": f"Design 12x12 sprite `{m['sprite']['id']}`: {m['sprite']['theme']}.", "inputs": si, "output_fields": {"pixels": "list", "origin": "list", "filter": "str"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('art_assets')}\nOutput ONLY one JSON object with exact keys: pixels, origin, filter. `pixels` = 12 strings of length 12 using EVERY symbol in inputs.symbols at least once, all non-'.' pixels 4-connected, row 8 col 6 opaque, origin=[6,8], filter='nearest'."},
                {"role": "user", "content": json.dumps({"sprite_id": m["sprite"]["id"], "theme": m["sprite"]["theme"], "inputs": si}, indent=2)},
            ],
            "verify": lambda obj, si=si: set(obj) == {"pixels", "origin", "filter"} and all(v_sprite(si, obj).values()),
        })
    # 5. game_design_math (causal key order!)
    if "math" in m:
        mi = m["math"]
        pf = Fraction(mi["prob"])
        dr = int(mi["draws"])
        exp_alo = 1 - (1 - pf) ** dr
        exp_ms = pf * dr * 4
        tasks.append({
            "task_id": f"s{m['step']}_math",
            "competency": "game_design_math",
            "inky_tier": "base",
            "inputs": mi,
            "visible": {"brief": f"Exact rational loot math for {mi['id']}.", "inputs": mi, "output_fields": {"charm_probability": "str", "at_least_one": "str", "mean_shards": "str"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('game_design_math')}\nOutput ONLY one JSON object with keys in causal order: charm_probability, at_least_one, mean_shards (exact reduced rational strings)."},
                {"role": "user", "content": json.dumps({"task": f"p={mi['prob']}, draws={dr}, 4 shards per charm. Compute charm_probability=p, at_least_one=1-(1-p)^draws, mean_shards=draws*p*4.", "inputs": mi}, indent=2)},
            ],
            "verify": lambda obj, pf=pf, exp_alo=exp_alo, exp_ms=exp_ms: set(obj) == {"charm_probability", "at_least_one", "mean_shards"} and v_rat(obj["charm_probability"], str(pf)) and v_rat(obj["at_least_one"], str(exp_alo)) and v_rat(obj["mean_shards"], str(exp_ms)),
        })
    # 5b. game_design_math (multi-constraint combat economy — 100% model-authored, zero hardcoded defaults!)
    if "combat_economy" in m:
        ce = m["combat_economy"]
        def _verify_econ(obj: dict, ce=ce) -> bool:
            req = {"weapon_dmg", "stamina_cost", "drop_prob", "gold_reward"}
            if not req.issubset(obj):
                return False
            wd = int(obj["weapon_dmg"])
            sc = int(obj["stamina_cost"])
            gr = int(obj["gold_reward"])
            dp = Fraction(str(obj["drop_prob"]))
            tot_s = ce["stamina_cap"] + (ce["max_turns"] - 1) * ce["regen_per_turn"]
            att = min(ce["max_turns"], tot_s // max(1, sc))
            ev = dp * gr
            return (
                0 < dp < 1
                and sc >= ce["regen_per_turn"] + 2
                and att * wd >= ce["boss_hp"]
                and 1 <= wd <= ce["boss_hp"] // 3
                and ce["ev_gold_band"][0] <= ev <= ce["ev_gold_band"][1]
            )
        tasks.append({
            "task_id": f"s{m['step']}_econ",
            "competency": "game_design_math",
            "inky_tier": "base",
            "inputs": ce,
            "is_combat_economy": True,
            "visible": {"brief": "Synthesize exact multi-constraint boss combat economy.", "inputs": ce, "output_fields": {"weapon_dmg": "int", "stamina_cost": "int", "drop_prob": "str", "gold_reward": "int"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('game_design_math')}\nOutput ONLY one JSON object with exact keys: weapon_dmg (int), stamina_cost (int), drop_prob (reduced fraction string like '3/10'), gold_reward (int)."},
                {"role": "user", "content": json.dumps({"inputs": ce, "constraints": [f"stamina_cost >= {ce['regen_per_turn'] + 2}", f"1 <= weapon_dmg <= {ce['boss_hp'] // 3}", f"total_stamina = {ce['stamina_cap']} + ({ce['max_turns']}-1)*{ce['regen_per_turn']}; attacks = min({ce['max_turns']}, floor(total_stamina / stamina_cost)); attacks * weapon_dmg >= {ce['boss_hp']}", f"drop_prob * gold_reward inside [{ce['ev_gold_band'][0]}, {ce['ev_gold_band'][1]}]"]}, indent=2)},
            ],
            "verify": _verify_econ,
        })
    # 6. debugging
    if "debug" in m:
        di = m["debug"]
        tasks.append({
            "task_id": f"s{m['step']}_dbg",
            "competency": "debugging",
            "inky_tier": "systems",
            "inputs": di,
            "visible": {"brief": "Trace exact combat cooldown boundary.", "inputs": di, "output_fields": {"write_cooldown_at": "str", "blocked_when": "str", "hp_trace": "list"}},
            "messages": [
                {"role": "system", "content": f"{read_skill('debugging')}\nOutput ONLY one JSON object with exact keys: write_cooldown_at ('accepted_contact'), blocked_when ('frame_lt_ready'), hp_trace (list of ints after each contact)."},
                {"role": "user", "content": json.dumps({"inputs": di}, indent=2)},
            ],
            "verify": lambda obj, di=di: set(obj) == {"write_cooldown_at", "blocked_when", "hp_trace"} and all(v_hit(di, obj).values()),
        })
    return tasks


def safe_write_model_files(workspace: Path, files_list: list[dict]) -> list[str]:
    written = []
    ws_res = workspace.resolve()
    for item in files_list:
        rel = str(item.get("path", "")).lstrip("/\\")
        if not rel or ".." in rel:
            continue
        dst = (workspace / rel).resolve()
        if not str(dst).startswith(str(ws_res)):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        content = item.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, indent=2) + "\n"
        dst.write_text(content, encoding="utf-8")
        written.append(rel)
    return written


def build_compact_workspace_cert(workspace: Path, last_eval: dict, notebook: dict) -> dict:
    files = []
    for p in sorted(workspace.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            files.append({"path": str(p.relative_to(workspace)).replace("\\", "/"), "bytes": p.stat().st_size})
    return {
        "existing_files": files,
        "core_benchmark_100": last_eval["core_benchmark_100"],
        "richness_bonus": last_eval["richness_bonus"],
        "track_scores": {k: f"{v['score']}/{v['max_score']}" for k, v in last_eval["tracks"].items()},
        "chrome_checks": last_eval["tracks"]["A_chrome_runtime_30"].get("checks", {}),
        "chrome_js_errors": last_eval["tracks"]["A_chrome_runtime_30"].get("js_errors", []),
        "chrome_http_errors": last_eval["tracks"]["A_chrome_runtime_30"].get("http_errors", []),
        "world_counts": last_eval["tracks"]["C_crystalis_zelda_world_24"].get("counts", {}),
        "world_issues": last_eval["tracks"]["C_crystalis_zelda_world_24"].get("issues", []),
        "contract_issues": last_eval["tracks"]["B_ludojinn_contracts_36"].get("issues", []),
        "recent_failures": notebook.get("failures", [])[-4:],
    }


def apply_verified_contract(workspace: Path, task: dict, obj: dict):
    data = workspace / "data"
    data.mkdir(parents=True, exist_ok=True)
    comp = task["competency"]
    if comp == "art_assets":
        p = data / "sprites.json"
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        cur[task["sprite_id"]] = {**task["inputs"], **obj}
        p.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    elif comp == "character_design":
        p = data / "characters.json"
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        cur = [c for c in cur if c["inputs"]["name"] != task["inputs"]["name"]]
        cur.append({"inputs": task["inputs"], "artifact": obj})
        p.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    elif comp == "game_writing":
        pc = data / "encounters_contracts.json"
        cur = json.loads(pc.read_text(encoding="utf-8")) if pc.exists() else {}
        cur[task["enc_id"]] = {"inputs": task["inputs"], "artifact": obj}
        pc.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        (data / "encounters.json").write_text(json.dumps({k: v["artifact"] for k, v in cur.items()}, indent=2) + "\n", encoding="utf-8")
    elif comp == "game_design_humanities":
        p = data / "humanities.json"
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        cur.append({"inputs": task["inputs"], "artifact": obj})
        p.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    elif comp == "game_design_math":
        p = data / "balance_math.json"
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"loot_tables": []}
        if task.get("is_combat_economy"):
            cur["combat_economy"] = {
                **task["inputs"],
                "weapon_dmg": int(obj["weapon_dmg"]),
                "stamina_cost": int(obj["stamina_cost"]),
                "drop_prob": str(obj["drop_prob"]),
                "gold_reward": int(obj["gold_reward"]),
            }
        else:
            cur["loot_tables"] = [lt for lt in cur.get("loot_tables", []) if lt["id"] != task["inputs"]["id"]]
            cur["loot_tables"].append({"id": task["inputs"]["id"], "draws": task["inputs"]["draws"], **obj})
        p.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    elif comp == "debugging":
        p = data / "debug_and_perf.json"
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"frame_budget_us": 16660}
        cur["cooldown_case"] = {"inputs": task["inputs"], "artifact": obj}
        p.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")


def _target_pass_ok(kind: str, ev: dict) -> bool:
    if kind in ("contracts_plus_world", "contracts_plus_world_expand"):
        return bool(ev["tracks"]["C_crystalis_zelda_world_24"].get("pass"))
    if kind in ("engine_build", "engine_refine"):
        ta = ev["tracks"]["A_chrome_runtime_30"]
        return bool(ta.get("pass")) and float(ta.get("score", 0.0)) >= 28.0
    return False


def _collect_repair_diagnostics(kind: str, ev: dict) -> list[str]:
    diags = []
    ta = ev["tracks"]["A_chrome_runtime_30"]
    tc = ev["tracks"]["C_crystalis_zelda_world_24"]
    if kind in ("engine_build", "engine_refine"):
        for e in ta.get("js_errors", []):
            diags.append(f"CHROME_JS_ERROR: {e}")
        for e in ta.get("http_errors", []):
            diags.append(f"CHROME_HTTP_ERROR: {e}")
        for ck, ok in ta.get("checks", {}).items():
            if not ok:
                diags.append(f"CHROME_CHECK_FAILED: {ck} (std={ta.get('canvas_std')}, uniq={ta.get('canvas_unique_colors')}, move_diff={ta.get('movement_pixel_diff')}, action_diff={ta.get('action_pixel_diff')}, raf_p95={ta.get('raf_p95_ms')})")
    if kind in ("contracts_plus_world", "contracts_plus_world_expand"):
        for iss in tc.get("issues", []):
            diags.append(f"WORLD_ISSUE: {iss}")
    return diags


def _build_file_prompt(m: dict, ws: Path, cert: dict) -> tuple[list[dict] | None, str | None]:
    file_fmt = (
        "OUTPUT FORMAT (strict, NO JSON string escaping needed):\n"
        "HYPOTHESIS: <one concise sentence>\n"
        "=== FILE: <relative/path> ===\n"
        "<complete raw file contents>\n"
        "=== END FILE ===\n"
    )
    if m["kind"] == "contracts_plus_world":
        return (
            [
                {
                    "role": "system",
                    "content": (
                        f"{read_skill('crystalis_action_rpg')}\n\n{read_skill('zelda_secrets_craft')}\n\n"
                        f"{read_skill('islamic_golden_age_themes')}\n\n{read_skill('inductive_autoresearch_loop')}\n\n"
                        "Author `data/world_rooms.json` from scratch for a Crystalis-like Islamic Golden Age action-RPG with Zelda secrets.\n"
                        "Schema REQUIRED for `data/world_rooms.json`:\n"
                        "{\"title\": str, \"start\": {\"room\": str, \"x\": int, \"y\": int}, \"rooms\": ["
                        "  {\"id\": str, \"title\": str, \"region\": str, \"biome\": \"oasis\"|\"sanctum\"|\"aqueduct\"|\"observatory\", "
                        "   \"grid\": [12 strings of EXACT length 16 using . # ~ C F R D G B], "
                        "   \"exits\": [{\"x\": int, \"y\": int, \"targetRoom\": str, \"targetX\": int, \"targetY\": int}], "
                        "   \"npcs\": [{\"id\": str, \"name\": str, \"x\": int, \"y\": int, \"sprite\": str, \"encounterId\": str}], "
                        "   \"enemies\": [{\"id\": str, \"name\": str, \"boss\": bool, \"x\": int, \"y\": int, \"hp\": int, \"maxHp\": int, \"damage\": int, \"weakTo\": str, \"rewardBlade\": str (optional), \"rewardSeal\": str (optional)}], "
                        "   \"chests\": [{\"id\": str, \"x\": int, \"y\": int, \"rewardBlade\": str (optional), \"rewardHeart\": int (optional), \"hidden\": bool, \"revealFlag\": str (optional), \"requiresSecret\": str (optional)}], "
                        "   \"braziers\": [{\"x\": int, \"y\": int, \"lit\": false}] (optional), "
                        "   \"blocks\": [{\"id\": str, \"x\": int, \"y\": int, \"locked\": false}] (optional), "
                        "   \"chimes\": [{\"x\": int, \"y\": int, \"activated\": false}] (optional), "
                        "   \"secrets\": [{\"id\": str, \"kind\": \"cracked_wall\"|\"push_rosette\"|\"ice_bridge\"|\"brazier_puzzle\"|\"illusion_wall\"|\"chime_puzzle\", \"requiresBlade\": \"wind\"|\"water\"|\"flame\"|\"resonance\", \"requiresLevel\": int, \"flag\": str, \"label\": str}]}"
                        "]}\n"
                        "CRITICAL INVARIANTS:\n"
                        "- Build 5 interconnected rooms (`courtyard_astrolabe`, `date_palm_oasis`, `sanctum_east_wind`, `qanat_aqueduct`, `lantern_cloister`).\n"
                        "- Player starts with `wind` blade in `courtyard_astrolabe` at a walkable `.` tile.\n"
                        "- EVERY grid row must have length 16 and 12 rows total.\n"
                        "- EVERY exit targetX/targetY MUST land on a walkable `.` or `D` tile (NEVER `#`, `~`, `C`, or `G`!).\n"
                        "- `water` blade MUST be awarded by defeating a boss or opening a chest reachable with `wind`; `flame` blade gated behind a `water` `ice_bridge` secret; `resonance` blade gated behind a `flame` `brazier_puzzle` secret!\n"
                        "- Include at least 4 distinct Zelda secrets (`cracked_wall`, `push_rosette`, `ice_bridge`, `brazier_puzzle`) and at least 1 boss!\n\n"
                        + file_fmt
                        + "Emit `=== FILE: data/world_rooms.json ===` containing valid JSON."
                    ),
                },
                {"role": "user", "content": json.dumps({"workspace_certificate": cert}, indent=2)},
            ],
            "data/world_rooms.json",
        )
    if m["kind"] == "contracts_plus_world_expand" and (ws / "data" / "world_rooms.json").exists():
        cur_world = (ws / "data" / "world_rooms.json").read_text(encoding="utf-8")
        return (
            [
                {
                    "role": "system",
                    "content": (
                        f"{read_skill('zelda_secrets_craft')}\n\n{read_skill('inductive_autoresearch_loop')}\n\n"
                        "Expand `data/world_rooms.json` by adding ONE new connected room while preserving ALL existing rooms, exits, blades, bosses, and secrets intact.\n"
                        "Ensure ALL grid rows are 12x16 and ALL bidirectional exits land ONLY on `.` or `D` tiles (NEVER `#`, `~`, `C`, or `G`!).\n\n"
                        + file_fmt
                        + "Emit `=== FILE: data/world_rooms.json ===` containing the complete valid updated JSON."
                    ),
                },
                {"role": "user", "content": json.dumps({"instruction": m["new_room_prompt"], "current_world_rooms_json": cur_world[:14000], "workspace_certificate": cert}, indent=2)},
            ],
            "data/world_rooms.json",
        )
    if m["kind"] in ("engine_build", "engine_refine"):
        existing_code = {}
        for rel in ("index.html", "src/engine.js"):
            fp = ws / rel
            if fp.exists():
                existing_code[rel] = fp.read_text(encoding="utf-8")[:12000]
        world_sample = (ws / "data" / "world_rooms.json").read_text(encoding="utf-8")[:4000] if (ws / "data" / "world_rooms.json").exists() else ""
        return (
            [
                {
                    "role": "system",
                    "content": (
                        f"{read_skill('crystalis_action_rpg')}\n\n{read_skill('zelda_secrets_craft')}\n\n"
                        f"{read_skill('islamic_golden_age_themes')}\n\n{read_skill('inductive_autoresearch_loop')}\n\n"
                        "You are inductively authoring/refining the playable HTML5 Canvas + WebAudio game in `workspace/`.\n"
                        "IMPORTANT RUNTIME REQUIREMENTS TESTED LIVE BY REAL HEADLESS CHROME CDP:\n"
                        "1. `index.html` renders `<canvas id=\"game\" width=\"512\" height=\"384\">` with ZERO uncaught JS errors and ZERO HTTP >= 400 errors.\n"
                        "2. Load `./data/world_rooms.json`, `./data/sprites.json`, `./data/encounters.json` via `fetch(...)` with graceful fallback so a rich Girih tile courtyard renders immediately on frame 1 even while/if optional files load.\n"
                        "3. Holding `ArrowRight`/`d`/`ArrowDown`/`s`/`ArrowLeft`/`a`/`ArrowUp`/`w` MUST visibly move the player sprite on canvas (and keep tile collisions clean so player does not get stuck at spawn!).\n"
                        "4. Holding and releasing `Space` or `j` MUST charge the equipped elemental blade (Lv1 -> Lv2 -> Lv3) with a visible charge aura/bar AND fire a large bright elemental slash/beam projectile across the canvas! Keys `1`-`4` switch blades (`wind`, `water`, `flame`, `resonance`) and update HUD colors visibly. Key `e` interacts with chests/NPCs.\n"
                        "5. Render rich Islamic Golden Age zellige/girih colors (>=12 distinct colors), crisp HUD bar (HP, MP, Charge, Blades, Astrolabe secret chime indicator), cracked walls `C`, water `~` / ice bridges `I`, rosettes `R`, braziers, illusion walls `F`, enemies, bosses, and SweepWeave dialogue overlay.\n"
                        "6. Keep `index.html` + `src/engine.js` 100% self-contained vanilla JS (zero external CDNs, zero build step).\n\n"
                        + file_fmt
                        + "Emit BOTH `=== FILE: index.html ===` and `=== FILE: src/engine.js ===`."
                    ),
                },
                {"role": "user", "content": json.dumps({"goal": m["goal"], "workspace_certificate": cert, "world_rooms_preview": world_sample, "existing_code": existing_code}, indent=2)},
            ],
            "src/engine.js",
        )
    return None, None


def run_inductive_arm(arm_name: str, *, mode: str, max_steps: int, sleep_s: int = 20) -> dict:
    """Execute one inductive benchmark arm starting from a COMPLETELY EMPTY `workspace/`!
    Modes:
      - `bonsai_only`: ONLY Local Bonsai 2.5 27B (`arm_6_verifier_iterative`) on RTX 5080
      - `inky_only`:   ONLY Cloud Free-Tier Inkling-2-Mini (`v2` specialists + `base@8192`, $0.00)
      - `sequential`:  Local Bonsai (`arm_6`) -> Live AMD XDNA2 NPU Agonist -> Clean Unanchored Free Inkling-2-Mini!
    """
    run_dir = RUNS_DIR / arm_name
    ws = run_dir / "workspace"
    ss_dir = run_dir / "screenshots"
    nb_p = run_dir / "design_notebook.json"
    led_p = run_dir / "arm_ledger.json"
    ws.mkdir(parents=True, exist_ok=True)

    notebook = json.loads(nb_p.read_text(encoding="utf-8")) if nb_p.exists() else {"revisions": [], "failures": []}
    arm_ledger = json.loads(led_p.read_text(encoding="utf-8")) if led_p.exists() else {
        "arm": arm_name, "mode": mode, "started_utc": datetime.now(timezone.utc).isoformat(), "steps": [],
    }
    completed_steps = {s["step"] for s in arm_ledger["steps"]}
    milestones = [m for m in INDUCTIVE_MILESTONES if m["step"] <= max_steps]

    for m in milestones:
        step = m["step"]
        if step in completed_steps:
            print(f"[{arm_name}] Step {step:02d} ({m['name']}) already completed -> resuming.", flush=True)
            continue

        t0 = time.perf_counter()
        print(f"\n================ [{arm_name} | Step {step:02d}/{max_steps}] {m['name']} ({m['kind']}) ================", flush=True)
        STATUS_JSON.write_text(json.dumps({"arm": arm_name, "mode": mode, "step": step, "name": m["name"], "updated_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")

        before_ev = evaluate_workspace(ws, run_chrome=(ws / "index.html").exists())
        provenance = {}
        npu_meta = None
        inky_calls = 0
        bonsai_calls = 0

        # Reusable Bonsai server within this step (avoids double 27B load/unload per step!)
        bcli = LocalBonsaiClient() if mode in ("bonsai_only", "sequential") else None
        if bcli is not None:
            bcli.start()

        try:
            # -------------------------------------------------------------------
            # PART 1: LudoJinn Skill-Contract Tasks (Sprites, NPCs, SweepWeave, Humanities, Math, Economy, Debug)
            # -------------------------------------------------------------------
            c_tasks = make_contract_tasks(m)
            if c_tasks:
                bonsai_out = {}
                if bcli is not None:
                    for t in c_tasks:
                        res = bcli.chat(t["messages"], max_tokens=640)
                        bonsai_calls += 1
                        obj = extract_json_obj(res["text"])
                        ok = False
                        if obj is not None:
                            try:
                                ok = bool(t["verify"](obj))
                            except Exception:
                                ok = False
                        bonsai_out[t["task_id"]] = {"raw": res, "obj": obj, "ok": ok}
                        print(f"  [Bonsai arm_6] {t['task_id']:12s} ({t['competency']:22s}) -> ok={ok} ({res['wall_s']}s)", flush=True)

                route_dec = {}
                if mode == "sequential":
                    pkts = [{"task_id": t["task_id"], "competency": t["competency"], "visible": t["visible"], "bonsai_pred": bonsai_out[t["task_id"]]["raw"], "bonsai_ok": bonsai_out[t["task_id"]]["ok"]} for t in c_tasks]
                    npu_res = run_xdna2_npu_router(pkts)
                    npu_meta = npu_res["npu_meta"]
                    route_dec = {d["task_id"]: d["decision"] for d in npu_res["decisions"]}
                    print(f"  [XDNA2 NPU Agonist] {npu_meta['npu_ms_per_decision']} ms/dec | cos_q4={npu_meta['cosine_logits_npu_vs_cpu_q4']} | accepted_bonsai={sum(1 for v in route_dec.values() if v=='accept_bonsai')}/{len(c_tasks)}", flush=True)

                icli = FreeInkyClient() if mode in ("inky_only", "sequential") else None
                try:
                    for t in c_tasks:
                        tid = t["task_id"]
                        if mode == "bonsai_only":
                            if bonsai_out[tid]["ok"]:
                                apply_verified_contract(ws, t, bonsai_out[tid]["obj"])
                                provenance[tid] = "bonsai_arm6"
                            else:
                                provenance[tid] = "bonsai_arm6_failed"
                                notebook["failures"].append({"step": step, "task": tid, "model": "bonsai_arm6", "reason": "failed_strict_verifier"})
                        elif mode == "sequential" and route_dec.get(tid) == "accept_bonsai":
                            apply_verified_contract(ws, t, bonsai_out[tid]["obj"])
                            provenance[tid] = "bonsai_arm6"
                        else:
                            tier = t["inky_tier"]
                            mtok = 4096 if tier == "base" else 1800
                            res = icli.chat(tier, t["messages"], max_tokens=mtok, cache_tag=f"{arm_name}_s{step}_{tid}")
                            inky_calls += 1
                            obj = extract_json_obj(res["text"])
                            ok = False
                            if obj is not None:
                                try:
                                    ok = bool(t["verify"](obj))
                                except Exception:
                                    ok = False
                            if not ok and tier != "base":
                                res2 = icli.chat("base", t["messages"], max_tokens=4096, cache_tag=f"{arm_name}_s{step}_{tid}_base")
                                inky_calls += 1
                                obj2 = extract_json_obj(res2["text"])
                                if obj2 is not None:
                                    try:
                                        if t["verify"](obj2):
                                            obj, ok, tier = obj2, True, "base_fallback"
                                    except Exception:
                                        pass
                            print(f"  [InkyMini free/{tier}] {tid:12s} ({t['competency']:22s}) -> ok={ok} ({res['wall_s']}s)", flush=True)
                            if ok:
                                apply_verified_contract(ws, t, obj)
                                provenance[tid] = f"inky_{tier}"
                            else:
                                provenance[tid] = f"inky_{tier}_failed"
                                notebook["failures"].append({"step": step, "task": tid, "model": f"inky_{tier}", "reason": "failed_strict_verifier"})
                finally:
                    if icli is not None:
                        icli.close()

            # Granular Checkpoint AFTER Part 1: verified LudoJinn contracts are NEVER lost by a Part 2 rollback!
            bak_contracts = run_dir / "_ws_after_contracts"
            if bak_contracts.exists():
                shutil.rmtree(bak_contracts)
            shutil.copytree(ws, bak_contracts)
            after_contracts_ev = evaluate_workspace(ws, run_chrome=(ws / "index.html").exists())
            cert = build_compact_workspace_cert(ws, after_contracts_ev, notebook)

            # -------------------------------------------------------------------
            # PART 2: Inductive World-Graph or HTML5/JS Engine Authoring (ZERO Pre-Written Code!)
            # -------------------------------------------------------------------
            file_prompt, default_path = _build_file_prompt(m, ws, cert)
            wrote_files: list[str] = []
            hypothesis = ""
            best_ev = after_contracts_ev
            best_bak = bak_contracts
            best_source = "contracts_only"

            def _try_candidate(cand_tag: str, prompt_msgs: list[dict], *, use_bonsai: bool, allow_repair: bool) -> tuple[dict, list[str], str, Path | None]:
                nonlocal bonsai_calls, inky_calls
                # Always start candidate cleanly from bak_contracts (ZERO draft anchoring across models per RQ-24!)
                shutil.rmtree(ws)
                shutil.copytree(bak_contracts, ws)
                if use_bonsai:
                    fres = bcli.chat(prompt_msgs, max_tokens=4096)
                    bonsai_calls += 1
                else:
                    icli2 = FreeInkyClient()
                    try:
                        fres = icli2.chat("base", prompt_msgs, max_tokens=8192, cache_tag=f"{arm_name}_s{step}_{m['name']}_{cand_tag}")
                        inky_calls += 1
                    finally:
                        icli2.close()

                hyp, files_list = extract_model_files(fres["text"], default_path=default_path)
                wf = safe_write_model_files(ws, files_list) if files_list else []
                print(f"  [{cand_tag}] Emitted {len(wf)} files ({wf}) in {fres['wall_s']}s ({fres['generated_tokens']} tok)", flush=True)
                if not wf:
                    notebook["failures"].append({"step": step, "task": m["name"], "model": cand_tag, "reason": "no_extractable_files", "excerpt": fres["text"][:200]})
                    return after_contracts_ev, [], hyp, None

                cand_ev = evaluate_workspace(ws, run_chrome=(ws / "index.html").exists())
                print(f"  [{cand_tag} eval #1] core={cand_ev['core_benchmark_100']}/100 total={cand_ev['total_score']} A={cand_ev['tracks']['A_chrome_runtime_30']['score']}/30 C={cand_ev['tracks']['C_crystalis_zelda_world_24']['score']}/24", flush=True)

                # Up to 1 verifier-guided inductive self-repair turn if Chrome CDP or World BFS reported concrete issues!
                diags = _collect_repair_diagnostics(m["kind"], cand_ev)
                if allow_repair and diags and not _target_pass_ok(m["kind"], cand_ev):
                    cur_written = {rel: (ws / rel).read_text(encoding="utf-8")[:12000] for rel in wf if (ws / rel).exists()}
                    repair_msgs = [
                        prompt_msgs[0],
                        {
                            "role": "user",
                            "content": json.dumps({
                                "repair_task": "Fix EVERY listed objective verifier/Chrome CDP diagnostic below and re-emit the complete repaired file(s) using `=== FILE: <path> === ... === END FILE ===`.",
                                "diagnostics": diags[:10],
                                "current_files": cur_written,
                            }, indent=2),
                        },
                    ]
                    if use_bonsai:
                        rres = bcli.chat(repair_msgs, max_tokens=4096)
                        bonsai_calls += 1
                    else:
                        icli3 = FreeInkyClient()
                        try:
                            rres = icli3.chat("base", repair_msgs, max_tokens=8192, cache_tag=f"{arm_name}_s{step}_{m['name']}_{cand_tag}_repair1")
                            inky_calls += 1
                        finally:
                            icli3.close()
                    rhyp, rfiles = extract_model_files(rres["text"], default_path=default_path)
                    if rfiles:
                        bak_pre_rep = run_dir / f"_ws_pre_rep_{cand_tag}"
                        if bak_pre_rep.exists():
                            shutil.rmtree(bak_pre_rep)
                        shutil.copytree(ws, bak_pre_rep)
                        rwf = safe_write_model_files(ws, rfiles)
                        rep_ev = evaluate_workspace(ws, run_chrome=(ws / "index.html").exists())
                        print(f"  [{cand_tag} repair #1] core={rep_ev['core_benchmark_100']}/100 total={rep_ev['total_score']} A={rep_ev['tracks']['A_chrome_runtime_30']['score']}/30 C={rep_ev['tracks']['C_crystalis_zelda_world_24']['score']}/24", flush=True)
                        if rep_ev["total_score"] >= cand_ev["total_score"]:
                            cand_ev, wf = rep_ev, sorted(set(wf + rwf))
                            hyp = rhyp or hyp
                        else:
                            shutil.rmtree(ws)
                            shutil.copytree(bak_pre_rep, ws)
                        shutil.rmtree(bak_pre_rep, ignore_errors=True)

                snap = run_dir / f"_ws_cand_{cand_tag}"
                if snap.exists():
                    shutil.rmtree(snap)
                shutil.copytree(ws, snap)
                return cand_ev, wf, hyp, snap

            cand_snaps: list[Path] = []
            if file_prompt is not None:
                if mode == "bonsai_only":
                    cev, cwf, chyp, csnap = _try_candidate("bonsai_arm6", file_prompt, use_bonsai=True, allow_repair=True)
                    if csnap:
                        cand_snaps.append(csnap)
                    if csnap and cev["total_score"] >= best_ev["total_score"]:
                        best_ev, best_bak, wrote_files, hypothesis, best_source = cev, csnap, cwf, chyp, "bonsai_arm6"
                elif mode == "inky_only":
                    cev, cwf, chyp, csnap = _try_candidate("inky_base_8192", file_prompt, use_bonsai=False, allow_repair=True)
                    if csnap:
                        cand_snaps.append(csnap)
                    if csnap and cev["total_score"] >= best_ev["total_score"]:
                        best_ev, best_bak, wrote_files, hypothesis, best_source = cev, csnap, cwf, chyp, "inky_base_8192"
                else:
                    # Sequential arm_3: Local Bonsai drafts FIRST on RTX 5080 -> Objective Verifier -> Clean Unanchored Free InkyMini only if needed!
                    bev, bwf, bhyp, bsnap = _try_candidate("bonsai_arm6", file_prompt, use_bonsai=True, allow_repair=False)
                    if bsnap:
                        cand_snaps.append(bsnap)
                    provenance["bonsai_part2_score"] = bev["total_score"]
                    if bsnap and bev["total_score"] >= best_ev["total_score"]:
                        best_ev, best_bak, wrote_files, hypothesis, best_source = bev, bsnap, bwf, bhyp, "bonsai_arm6"

                    # Stop Bonsai before escalating to cloud free-tier InkyMini (keeps RTX 5080 cool!)
                    if bcli is not None:
                        bcli.stop()
                        bcli = None

                    if _target_pass_ok(m["kind"], bev) and bev["total_score"] > after_contracts_ev["total_score"]:
                        print(f"  [Sequential Gate] Bonsai arm_6 PASSED {m['kind']} cleanly -> ACCEPTED with 0 API calls!", flush=True)
                        provenance["part2_escalation"] = "accepted_bonsai_zero_api"
                    else:
                        print(f"  [Sequential Gate] Escalating {m['kind']} cleanly (unanchored per RQ-24) -> Free InkyMini base@8192...", flush=True)
                        iev, iwf, ihyp, isnap = _try_candidate("inky_base_8192", file_prompt, use_bonsai=False, allow_repair=True)
                        if isnap:
                            cand_snaps.append(isnap)
                        provenance["inky_part2_score"] = iev["total_score"]
                        if isnap and iev["total_score"] > best_ev["total_score"]:
                            best_ev, best_bak, wrote_files, hypothesis, best_source = iev, isnap, iwf, ihyp, "inky_base_8192"
                            provenance["part2_escalation"] = "escalated_inky_won"
                        else:
                            provenance["part2_escalation"] = "escalated_inky_kept_prior_best"

                # Materialize strictly the highest-scoring workspace snapshot!
                shutil.rmtree(ws)
                shutil.copytree(best_bak, ws)
                provenance["inductive_files"] = f"{best_source} ({len(wrote_files)} files: {wrote_files})"
                for s in cand_snaps:
                    shutil.rmtree(s, ignore_errors=True)
            shutil.rmtree(bak_contracts, ignore_errors=True)
        finally:
            if bcli is not None:
                bcli.stop()

        # Final authoritative evaluation + real headless Chrome screenshots of accepted step state!
        after_ev = evaluate_workspace(ws, screenshot_dir=ss_dir / f"step_{step:02d}", run_chrome=True)
        status = "accepted" if after_ev["total_score"] >= before_ev["total_score"] else "reverted_regression"
        if status == "accepted":
            notebook["revisions"].append({
                "step": step, "name": m["name"], "source": provenance.get("inductive_files", "contracts"),
                "hypothesis": hypothesis, "wrote_files": wrote_files,
                "core_100": after_ev["core_benchmark_100"], "total_score": after_ev["total_score"],
            })

        rec = {
            "step": step,
            "name": m["name"],
            "kind": m["kind"],
            "status": status,
            "hypothesis": hypothesis,
            "wrote_files": wrote_files,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "core_before": before_ev["core_benchmark_100"],
            "core_after": after_ev["core_benchmark_100"],
            "total_before": before_ev["total_score"],
            "total_after": after_ev["total_score"],
            "all_core_tracks_pass": after_ev["all_core_tracks_pass"],
            "track_scores": {k: v["score"] for k, v in after_ev["tracks"].items()},
            "chrome_checks": after_ev["tracks"]["A_chrome_runtime_30"].get("checks", {}),
            "chrome_errors": after_ev["tracks"]["A_chrome_runtime_30"].get("js_errors", []),
            "world_counts": after_ev["tracks"]["C_crystalis_zelda_world_24"].get("counts", {}),
            "provenance": provenance,
            "bonsai_calls": bonsai_calls,
            "inky_calls": inky_calls,
            "npu_meta": npu_meta,
            "paid_usd_spent": 0.0,
        }
        arm_ledger["steps"].append(rec)
        arm_ledger["latest_eval"] = after_ev
        arm_ledger["updated_utc"] = datetime.now(timezone.utc).isoformat()
        nb_p.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
        led_p.write_text(json.dumps(arm_ledger, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [{arm_name} Step {step:02d} -> {status}] core={rec['core_after']}/100 total={rec['total_after']} "
            f"| A={rec['track_scores']['A_chrome_runtime_30']}/30 B={rec['track_scores']['B_ludojinn_contracts_36']}/36 "
            f"C={rec['track_scores']['C_crystalis_zelda_world_24']}/24 D={rec['track_scores']['D_thematic_cohesion_10']}/10",
            flush=True,
        )

        # Commit arm progress to benchmark Git repo on accepted steps
        if status == "accepted":
            subprocess.run(["git", "-C", str(BENCH_ROOT), "add", "-A"], check=False)
            subprocess.run(["git", "-C", str(BENCH_ROOT), "commit", "-m", f"{arm_name} step-{step:02d}: core={rec['core_after']}/100 total={rec['total_after']}"], check=False)

        if sleep_s > 0 and step < max_steps:
            time.sleep(sleep_s)

    return arm_ledger


def update_comparison_summary():
    comp = {"updated_utc": datetime.now(timezone.utc).isoformat(), "arms": {}}
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir()):
            lp = d / "arm_ledger.json"
            if lp.exists():
                data = json.loads(lp.read_text(encoding="utf-8"))
                ev = data.get("latest_eval", {})
                comp["arms"][d.name] = {
                    "mode": data.get("mode"),
                    "steps_completed": len(data.get("steps", [])),
                    "core_benchmark_100": ev.get("core_benchmark_100", 0.0),
                    "richness_bonus": ev.get("richness_bonus", 0.0),
                    "total_score": ev.get("total_score", 0.0),
                    "all_core_tracks_pass": ev.get("all_core_tracks_pass", False),
                    "track_scores": {k: v.get("score", 0.0) for k, v in ev.get("tracks", {}).items()},
                    "total_bonsai_calls": sum(s.get("bonsai_calls", 0) for s in data.get("steps", [])),
                    "total_inky_calls": sum(s.get("inky_calls", 0) for s in data.get("steps", [])),
                    "paid_usd_spent": 0.0,
                }
    SUMMARY_JSON.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["arm_1_bonsai_arm6_only", "arm_2_inky_free_suite_only", "arm_3_sequential_bonsai_npu_inky"])
    ap.add_argument("--baseline-steps", type=int, default=3, help="Steps for single-model baseline arms 1 & 2")
    ap.add_argument("--overnight-steps", type=int, default=10, help="Steps for sequential overnight Bonsai+NPU+Inky arm 3")
    ap.add_argument("--sleep-s", type=int, default=20)
    args = ap.parse_args()

    mode_map = {
        "arm_1_bonsai_arm6_only": ("bonsai_only", args.baseline_steps),
        "arm_2_inky_free_suite_only": ("inky_only", args.baseline_steps),
        "arm_3_sequential_bonsai_npu_inky": ("sequential", args.overnight_steps),
    }
    for arm in args.arms:
        mode, n_steps = mode_map[arm]
        run_inductive_arm(arm, mode=mode, max_steps=n_steps, sleep_s=args.sleep_s)
        update_comparison_summary()
        try:
            subprocess.run([sys.executable, "-u", r"<NEON_LUDO_02_DIR>\scripts\check_tinker_billing_nl02.py"], check=False)
        except Exception:
            pass

    STATUS_JSON.write_text(json.dumps({"phase": "all_arms_completed", "updated_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    print(f"\n[INDUCTIVE BENCHMARK COMPLETE] Summary -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
