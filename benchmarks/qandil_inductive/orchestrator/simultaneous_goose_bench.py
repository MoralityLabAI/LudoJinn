"""Simultaneous Dual-Silicon Goose Benchmark Orchestrator:
  - Worker A (RTX 5080 GPU):      Local Inkling-2-Mini (18097) + Pocket Goblin Goose GDK App (`goblin-gdk.exe`)
  - Worker B (AMD XDNA2 NPU/RAM): Local Bonsai 2.5 27B MTP (52625, 0 MiB VRAM) + Goose CLI (`goose.exe 1.53.0`)

ZERO hand-written game code! Both agents start from COMPLETELY EMPTY Git workspaces,
use the 12 LudoJinn + Crystalis/Zelda/Islamic skills, call our objective benchmark verifier
(`evaluate_workspace.py`: real headless Chrome CDP + LudoJinn 8-competency + SweepWeave +
Crystalis-Zelda reachability BFS), and capture COMPLETE agent trace logs:
  - Inky GPU + Pocket Goblin: `inky-wire.jsonl`, `mcp-wire.jsonl`, `session.json`, `session.preflight.jsonl`, `gdk.json`
  - Bonsai 2.5 NPU + Goose:   `goose_stream.jsonl`, `mcp_trace.jsonl`, `bonsai-wire.jsonl`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BENCH_ROOT = Path(r"<QANDIL_BENCH_ROOT>")
HYBRID_ROOT = Path(r"<POCKET_GOBLIN_ROOT>")
SKILLS_DIR = BENCH_ROOT / "skills"
RUNS_DIR = BENCH_ROOT / "runs"
FEDERATION_DIR = BENCH_ROOT / "ludojinn_federation"
GOBLIN_GDK = Path(r"<GOBLIN_GDK_TARGET>\release\goblin-gdk.exe")
GOOSE_EXE = Path(r"<LOCAL_BIN_DIR>\goose.exe")
VERIFY_GATE = BENCH_ROOT / "benchmark" / "goose_verify_gate.py"
BENCH_MCP = BENCH_ROOT / "benchmark" / "goose_bench_mcp.py"
STATUS_JSON = BENCH_ROOT / "live_status.json"
SUMMARY_JSON = BENCH_ROOT / "benchmark_comparison.json"

CREATABLE_PATHS = [
    "index.html",
    "src/engine.js",
    "data/world_rooms.json",
    "data/sprites.json",
    "data/characters.json",
    "data/encounters.json",
    "data/encounters_contracts.json",
    "data/humanities.json",
    "data/balance_math.json",
    "data/debug_and_perf.json",
]

_STATUS_LOCK = threading.Lock()
_LIVE_STATE: dict[str, dict] = {}


def set_worker_status(worker: str, info: dict):
    with _STATUS_LOCK:
        _LIVE_STATE[worker] = {**info, "updated_utc": datetime.now(timezone.utc).isoformat()}
        STATUS_JSON.write_text(json.dumps({"mode": "simultaneous_gpu_npu_goose", "workers": _LIVE_STATE}, indent=2) + "\n", encoding="utf-8")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=20).stdout.strip()


def init_clean_git_workspace(ws: Path):
    ws.mkdir(parents=True, exist_ok=True)
    if not (ws / ".git").exists():
        git(ws, "init", "--quiet")
        git(ws, "-c", "user.name=Goose Bench", "-c", "user.email=goose-bench@local", "commit", "--quiet", "--allow-empty", "-m", "Empty benchmark workspace")
    (ws / "data").mkdir(exist_ok=True)
    (ws / "src").mkdir(exist_ok=True)


def commit_workspace_if_dirty(ws: Path, msg: str):
    if git(ws, "status", "--porcelain"):
        git(ws, "add", "-A")
        git(ws, "-c", "user.name=Goose Bench", "-c", "user.email=goose-bench@local", "commit", "--quiet", "-m", msg)
    (ws / "data").mkdir(exist_ok=True)
    (ws / "src").mkdir(exist_ok=True)


def build_skills_evidence_packet(out_path: Path) -> Path:
    """Compile all 12 SKILL.md files + exact benchmark schema cheat-sheet into an immutable evidence file for Pocket Goblin."""
    parts = [
        "# Qandil Inductive Benchmark: 12 Skills & Objective Contract Reference\n",
        "Build a zero-dependency, immediately playable HTML5 Canvas + WebAudio Crystalis-like top-down Action-RPG",
        "with respectful Islamic Golden Age themes (girih/zellige geometry, qandil lanterns, astrolabe, qanat aqueducts,",
        "amanah/shura/hikma/mizan, Maqam Hijaz chimes) and Zelda-style secrets (cracked walls C, push blocks onto rosettes R,",
        "water ~ frozen into ice bridges I, unlit braziers, illusion walls F, harmonic chimes).\n",
        "## Exact Verifier Tracks (Total Core = 100 pts + Richness Bonus)",
        "- Track A (30 pts, REAL headless Chrome CDP): `index.html` + `src/engine.js` -> `<canvas width=\"512\" height=\"384\">`, 0 JS errors, 0 HTTP >= 400 errors, >=12 distinct colors (`std > 6.0`), holding `ArrowRight`/`d` visibly moves player sprite (`move_diff > 0.08`), holding+releasing `Space` charges Lv1-Lv3 blade and fires visible elemental beam/slash (`action_diff > 0.03`), keys `1`-`4` switch blades, `e` interacts, `rAF p95 < 80ms`.",
        "- Track B (36 pts, exact `gamejinn.verify` contracts in `data/`):",
        "  1. `data/sprites.json`: `{id: {width:12, height:12, symbols:[...], anchor:[6,8], pixels:[12 strings of len 12, all symbols used, non-'.' 4-connected, row 8 col 6 opaque], origin:[6,8], filter:'nearest'}}`",
        "  2. `data/characters.json`: `[{inputs:{name, allowed_roles, prop, trade, pressure, stakeholders}, artifact:{name, role, silhouette, goal, voice, counterpart}}]`",
        "  3. `data/encounters_contracts.json`: `{enc_id: {inputs:{speaker, prop, rooms:[r1,r2]}, artifact:{speaker, line, options:[{label, reaction, trust_delta:1, next_room:r1},{label, reaction, trust_delta:-1, next_room:r2}]}}}` (+ `data/encounters.json` mapping `{enc_id: artifact}`)",
        "  4. `data/humanities.json`: `[{inputs:{groups:[...]}, artifact:{stakeholders:[...], mechanic (mentions 'token'), dynamic, interpretation, counterfactual (mentions 'wait'), playtest}}]` (all 5 prose fields distinct, 12..240 chars, >=3 words)",
        "  5. `data/balance_math.json`: `{loot_tables:[{id, draws, charm_probability, at_least_one, mean_shards}], combat_economy:{boss_hp, max_turns, stamina_cap, regen_per_turn, weapon_dmg, stamina_cost, drop_prob, gold_reward, ev_gold_band:[lo,hi]}}` (exact reduced fractions!)",
        "  6. `data/debug_and_perf.json`: `{frame_budget_us:16660, cooldown_case:{inputs:{start_hp, damage, cooldown_frames, contacts:[...]}, artifact:{write_cooldown_at:'accepted_contact', blocked_when:'frame_lt_ready', hp_trace:[...]}}}`",
        "- Track C (24 pts, `data/world_rooms.json` BFS solver): `title`, `start:{room,x,y}`, `rooms:[{id,title,region,biome,grid:[12 strings of len 16],exits:[{x,y,targetRoom,targetX,targetY}],npcs,enemies:[{id,name,boss,x,y,hp,maxHp,damage,weakTo,rewardBlade}],chests:[{id,x,y,rewardBlade,hidden,revealFlag,requiresSecret}],secrets:[{id,kind,requiresBlade,requiresLevel,flag,label}]}]`. Every exit targetX/targetY MUST land on `.` or `D`! Start with `wind`; make `water`, `flame`, `resonance` all obtainable through gated secrets/bosses (>=3 secrets, >=1 gated behind non-wind blade, >=1 defeatable boss).",
        "- Track D (10 pts): rich Islamic Golden Age, Crystalis, and Zelda vocabulary across authored files.\n",
    ]
    for sk_dir in sorted(SKILLS_DIR.iterdir()):
        sk_md = sk_dir / "SKILL.md"
        if sk_md.exists():
            parts.append(f"\n---\n### SKILL: {sk_dir.name}\n" + sk_md.read_text(encoding="utf-8").strip()[:1600])
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Bonsai 2.5 27B NPU (8K ctx) Loopback Wire-Logging & Context-Compacting Proxy
# ---------------------------------------------------------------------------

class BonsaiNpuWireProxy:
    """Loopback proxy (`52626 -> 52625`) for Goose CLI -> Bonsai 2.5 27B on AMD XDNA2 NPU.

    - Logs EVERY exact HTTP request and response (with token/speed telemetry) to `bonsai-wire.jsonl`
    - Keeps prompts safely inside the 8,192-token NPU context slot by archiving bulky older
      `write_file` payloads and truncating stale tool results when prompt chars grow large
    - Supports both streaming SSE and non-streaming responses cleanly!
    """

    def __init__(self, upstream_port: int, listen_port: int, wire_log: Path, disable_think: bool = True):
        self.upstream_url = f"http://127.0.0.1:{upstream_port}"
        self.listen_port = listen_port
        self.wire_log = wire_log
        self.disable_think = disable_think
        self.server = None
        self.thread = None
        self.turn = 0

    @staticmethod
    def _compact_messages_for_8k(messages: list[dict], max_chars: int = 16000) -> tuple[list[dict], int]:
        """Keep system + user brief + recent 4 messages intact; archive bulky older write_file bodies."""
        total = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
        if total <= max_chars or len(messages) <= 5:
            return messages, 0
        compacted = 0
        out = []
        keep_tail = 4
        cutoff = max(2, len(messages) - keep_tail)
        for idx, msg in enumerate(messages):
            if idx < 2 or idx >= cutoff:
                out.append(msg)
                continue
            m2 = dict(msg)
            # Archive large older write_file tool_call content strings
            if isinstance(m2.get("tool_calls"), list):
                new_tcs = []
                for tc in m2["tool_calls"]:
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    args_str = fn.get("arguments", "")
                    if isinstance(args_str, str) and len(args_str) > 350:
                        try:
                            a = json.loads(args_str)
                            if "content" in a and isinstance(a["content"], str) and len(a["content"]) > 200:
                                a["content"] = f"[archived {len(a['content'])} chars written earlier]"
                                fn["arguments"] = json.dumps(a, ensure_ascii=False)
                                compacted += 1
                        except Exception:
                            pass
                    tc2["function"] = fn
                    new_tcs.append(tc2)
                m2["tool_calls"] = new_tcs
            # Truncate bulky older tool responses
            if m2.get("role") == "tool" and isinstance(m2.get("content"), str) and len(m2["content"]) > 600:
                m2["content"] = m2["content"][:550] + "... [compacted older tool output]"
                compacted += 1
            out.append(m2)
        return out, compacted

    def start(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                try:
                    with urllib.request.urlopen(proxy.upstream_url + self.path, timeout=15) as r:
                        body = r.read()
                        self.send_response(r.status)
                        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

            def do_POST(self):
                size = int(self.headers.get("Content-Length", 0))
                raw_req = self.rfile.read(size)
                proxy.turn += 1
                turn_id = proxy.turn
                t0 = time.perf_counter()
                compacted = 0
                try:
                    req_obj = json.loads(raw_req.decode("utf-8"))
                    if isinstance(req_obj.get("messages"), list):
                        req_obj["messages"], compacted = proxy._compact_messages_for_8k(req_obj["messages"])
                    if proxy.disable_think and "think" not in req_obj:
                        req_obj["think"] = False
                    # Cap max_tokens to 1024 so every NPU turn completes in 2-7 min (always inside Goose's 10m HTTP timeout!)
                    if not req_obj.get("max_tokens") or int(req_obj["max_tokens"]) > 1024:
                        req_obj["max_tokens"] = 1024
                    fwd_bytes = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
                except Exception:
                    req_obj = {}
                    fwd_bytes = raw_req

                req = urllib.request.Request(
                    proxy.upstream_url + self.path,
                    data=fwd_bytes,
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=900) as r:
                        status = r.status
                        ctype = r.headers.get("Content-Type", "application/json")
                        self.send_response(status)
                        self.send_header("Content-Type", ctype)
                        if "text/event-stream" in ctype.lower():
                            self.send_header("Cache-Control", "no-cache")
                            self.end_headers()
                            chunks = []
                            while True:
                                chunk = r.read(1024)
                                if not chunk:
                                    break
                                chunks.append(chunk)
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            resp_raw = b"".join(chunks)
                        else:
                            resp_raw = r.read()
                            self.send_header("Content-Length", str(len(resp_raw)))
                            self.end_headers()
                            self.wfile.write(resp_raw)
                except urllib.error.HTTPError as he:
                    status = he.code
                    resp_raw = he.read()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp_raw)))
                    self.end_headers()
                    self.wfile.write(resp_raw)
                except Exception as exc:
                    status = 502
                    resp_raw = json.dumps({"error": str(exc)}).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp_raw)))
                    self.end_headers()
                    self.wfile.write(resp_raw)

                dt = round(time.perf_counter() - t0, 3)
                proxy.wire_log.parent.mkdir(parents=True, exist_ok=True)
                with proxy.wire_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "turn": turn_id,
                        "path": self.path,
                        "status": status,
                        "elapsed_s": dt,
                        "compacted_items": compacted,
                        "req_bytes": len(fwd_bytes),
                        "resp_bytes": len(resp_raw),
                        "resp_excerpt": resp_raw.decode("utf-8", errors="replace")[:1200],
                    }, ensure_ascii=False) + "\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", self.listen_port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


# ---------------------------------------------------------------------------
# Worker A: Inkling-2-Mini on RTX 5080 GPU via Pocket Goblin (`goblin-gdk.exe`)
# ---------------------------------------------------------------------------

def run_inky_gpu_pocket_goblin(rounds: int, iterations_per_round: int, base_url: str) -> dict:
    arm = "goose_inky_gpu_pocket_goblin"
    run_dir = RUNS_DIR / arm
    ws = run_dir / "workspace"
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    init_clean_git_workspace(ws)
    evidence_file = build_skills_evidence_packet(run_dir / "skills_evidence_packet.md")

    verifier_path = run_dir / "verifier.json"
    verifier_cfg = {
        "argv": [
            sys.executable, "-u", str(VERIFY_GATE),
            str(ws), "--run-dir", str(run_dir),
            "--arm-name", arm,
            "--mode", "Inky-2-Mini GPU (18097) + Pocket Goblin (Goose GDK)",
            "--pass-threshold", "82.0",
        ],
        "editable": CREATABLE_PATHS,
        "creatable": CREATABLE_PATHS,
        "timeout_seconds": 90,
    }
    verifier_path.write_text(json.dumps(verifier_cfg, indent=2) + "\n", encoding="utf-8")

    tool_cheatsheet = (
        "EXACT POCKET GOBLIN TOOL SIGNATURES (follow verbatim!):\n"
        "- `create_file`: {\"path\": \"data/world_rooms.json\", \"content\": \"<COMPLETE VALID FILE, NEVER write a placeholder — create_file works ONCE per path!>\"}\n"
        "- `context_read`: {\"uri\": \"data/world_rooms.json\"}  (argument MUST be `uri`, NOT `path` or `file_path`! Returns `handle`.)\n"
        "- `apply_edit`: {\"handle\": \"<handle from context_read>\", \"old\": \"<exact existing substring>\", \"new\": \"<replacement>\"}\n"
        "- `run_verifier`: {}  (runs real headless Chrome CDP + LudoJinn + World BFS and returns exact scores & errors!)\n"
        "KEEP EACH FILE CONCISE & COMPLETE (120-260 lines) so it never truncates.\n\n"
    )

    round_briefs = [
        tool_cheatsheet + (
            "ROUND 1 (Foundation — Playable Game + World + Secrets): "
            "Build an original Crystalis-like top-down Action-RPG with Islamic Golden Age themes and Zelda secrets from scratch in this empty workspace. "
            "Step 1: Call `create_file` for `data/world_rooms.json` with a COMPLETE valid JSON world (5 connected 12x16 rooms, ALL exit targetX/targetY landing on `.` or `D`, starting with `wind` blade, obtaining `water` -> `flame` -> `resonance` blades via gated Zelda secrets `cracked_wall`, `push_rosette`, `ice_bridge`, `brazier_puzzle` and >=1 defeatable boss). "
            "Step 2: Call `create_file` for `index.html` (`<canvas id=\"game\" width=\"512\" height=\"384\">` loading `./src/engine.js`) and `src/engine.js` (zero-dependency HTML5 Canvas + WebAudio Maqam Hijaz chimes, colorful girih/zellige tiles >=12 colors, WASD/Arrow movement visibly moving the player sprite, Space hold+release Lv1-Lv3 elemental sword charge beam, keys 1-4 blades, E interact, HUD). "
            "Step 3: Call `run_verifier` and fix any Chrome JS/HTTP errors or world BFS issues using `context_read(uri=...)` + `apply_edit(handle, old, new)`. "
            "Step 4: Once Track A (Chrome) and Track C (World) are green, also use `create_file` to write the 6 LudoJinn contract files in `data/` (`sprites.json`, `characters.json`, `encounters_contracts.json`, `encounters.json`, `humanities.json`, `balance_math.json`, `debug_and_perf.json`) per the Skills Evidence Packet, then call `run_verifier`!"
        ),
        tool_cheatsheet + (
            "ROUND 2 (LudoJinn 8-Competency Contracts & Bug Fixes): "
            "Call `run_verifier` first to inspect your current scores and missing tracks. "
            "Now create all missing LudoJinn contract files in `data/` via `create_file` (complete valid JSON on first write!) strictly satisfying every schema in the Skills Evidence Packet: "
            "`data/sprites.json`, `data/characters.json`, `data/encounters_contracts.json`, `data/encounters.json`, `data/humanities.json`, `data/balance_math.json` (exact reduced fractions + combat_economy), and `data/debug_and_perf.json` (exact cooldown hp_trace). "
            "Also fix any remaining Track A Chrome runtime or Track C world issues via `context_read(uri=...)` + `apply_edit`, then call `run_verifier`!"
        ),
        tool_cheatsheet + (
            "ROUND 3 (Playability, Visual Richness & Zelda Secrets Polish): "
            "Call `run_verifier` first to inspect your current scores. "
            "Use `context_read(uri=...)` + `apply_edit` on `src/engine.js` and `index.html` to make human playtesting awesome: rich sacred-geometry girih/zellige tiles, sprites rendered from `data/sprites.json`, vivid Lv1/Lv2/Lv3 elemental charge auras & projectiles, Astrolabe secret chime indicator, interactive SweepWeave NPC dialogue from `data/encounters.json`, minimap (`M`), save/load, and verify with `run_verifier`!"
        ),
    ]

    for rd in range(1, rounds + 1):
        led_p = run_dir / "arm_ledger.json"
        if led_p.exists():
            cur = json.loads(led_p.read_text(encoding="utf-8")).get("latest_eval", {})
            if cur.get("all_core_tracks_pass") and float(cur.get("core_benchmark_100", 0)) >= 92.0 and rd > 2:
                print(f"[Inky GPU + Pocket Goblin] Already at {cur['core_benchmark_100']}/100 (all tracks pass) -> stopping cleanly.", flush=True)
                break

        commit_workspace_if_dirty(ws, f"Pre-round {rd:02d} clean checkpoint")
        existing = [p.relative_to(ws).as_posix() for p in sorted(ws.rglob("*")) if p.is_file() and ".git" not in p.parts]
        missing = [p for p in CREATABLE_PATHS if p not in existing]
        verifier_cfg["creatable"] = missing
        verifier_path.write_text(json.dumps(verifier_cfg, indent=2) + "\n", encoding="utf-8")

        if missing:
            exist_note = (
                f"ALREADY EXISTING FILES (DO NOT call create_file on these; do NOT touch `data/world_rooms.json` if World is 24/24): {existing}\n"
                f"MISSING FILES TO CREATE NOW WITH `create_file`: {missing}\n"
                f"START TURN 1 IMMEDIATELY BY CALLING `create_file` FOR `{missing[0]}` (NEVER call `context_read` before calling `create_file`!).\n\n"
            )
        else:
            exist_note = f"ALL CORE FILES EXIST ({existing}). Use `run_verifier`, `context_read(uri=...)`, and `apply_edit(handle, old, new)` to polish and fix any remaining issues!\n\n"

        # Pick Round 1 brief if index.html/src/engine.js still missing, else Round 2/3 brief
        if "index.html" in missing or "src/engine.js" in missing:
            base_brief = round_briefs[0]
        elif any(m.startswith("data/") for m in missing):
            base_brief = round_briefs[1]
        else:
            base_brief = round_briefs[2]
        brief_text = exist_note + base_brief
        brief_p = run_dir / f"brief_r{rd:02d}.txt"
        brief_p.write_text(brief_text + "\n", encoding="utf-8")

        set_worker_status(arm, {"phase": f"round_{rd}/{rounds}", "hardware": "RTX 5080 GPU (18097)", "runtime": "Pocket Goblin (goblin-gdk.exe)"})
        print(f"\n[GPU | Inky + Pocket Goblin] Starting Round {rd}/{rounds}...", flush=True)

        env = {
            **os.environ,
            "MCP05_WIRE_LOG": str(traces / "inky-wire.jsonl"),
            "MCP05_SERVER_WIRE_LOG": str(traces / "mcp-wire.jsonl"),
            "MCP05_COMPACT_CREATE_HISTORY": "1",
            "MCP05_FEDERATION": str(FEDERATION_DIR),
        }
        for k in ("MCP05_FRESH_PROMPT", "MCP05_EPISODE_PREFIX_PATH", "MCP05_INDEX_ROUTER"):
            env.pop(k, None)

        cmd = [
            str(GOBLIN_GDK),
            "--repo", str(ws),
            "--goblin-cwd", str(HYBRID_ROOT),
            "--python", sys.executable,
            "--task-file", str(brief_p),
            "--evidence-file", str(evidence_file),
            "--session-file", str(traces / f"session_r{rd:02d}.json"),
            "--base-url", base_url,
            "--model", "inkling-2-mini",
            "--context-window", "32768",
            "--max-tokens", "8192",
            "--max-agent-iterations", str(iterations_per_round if rd > 1 else max(28, iterations_per_round)),
            "--max-tool-calls", str((iterations_per_round if rd > 1 else max(28, iterations_per_round)) * 2),
            "--budget", "4096",
            "--memory-mode", "typed",
            "--deduplicate-reads",
            "--verifier", str(verifier_path),
            "--timeout-secs", "1200",
        ]
        # Pass --allow-create whenever required workspace files are still missing (with verifier.json creatable = missing only!).
        # Once all files exist, omit --allow-create for pure multi-turn repair mode (`context_read` + `apply_edit` + `run_verifier`).
        if missing:
            cmd.append("--allow-create")
        gdk_out = traces / f"gdk_r{rd:02d}.json"
        gdk_err = traces / f"gdk_r{rd:02d}.stderr.log"
        t0 = time.perf_counter()
        with gdk_out.open("wb") as so, gdk_err.open("wb") as se:
            proc = subprocess.run(cmd, cwd=HYBRID_ROOT, env=env, stdout=so, stderr=se)
        dt = round(time.perf_counter() - t0, 1)
        commit_workspace_if_dirty(ws, f"Inky GPU + Pocket Goblin round {rd:02d}")

        # Ensure an authoritative post-round evaluation is always recorded
        subprocess.run(verifier_cfg["argv"], check=False, stdout=subprocess.DEVNULL)
        ev = json.loads(led_p.read_text(encoding="utf-8")).get("latest_eval", {}) if led_p.exists() else {}
        print(
            f"[GPU | Inky + Pocket Goblin] Round {rd}/{rounds} done in {dt}s (rc={proc.returncode}) -> "
            f"core={ev.get('core_benchmark_100', 0)}/100 total={ev.get('total_score', 0)}",
            flush=True,
        )
        set_worker_status(arm, {"phase": f"completed_round_{rd}", "core_100": ev.get("core_benchmark_100", 0), "total": ev.get("total_score", 0)})

    return json.loads((run_dir / "arm_ledger.json").read_text(encoding="utf-8")) if (run_dir / "arm_ledger.json").exists() else {}


# ---------------------------------------------------------------------------
# Worker B: Bonsai 2.5 27B MTP on AMD XDNA2 NPU (RAM) via Goose CLI (`goose.exe`)
# ---------------------------------------------------------------------------

def run_bonsai_npu_goose(rounds: int, max_turns_per_round: int, npu_port: int = 52625, proxy_port: int = 52626) -> dict:
    arm = "goose_bonsai25_npu"
    run_dir = RUNS_DIR / arm
    ws = run_dir / "workspace"
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    init_clean_git_workspace(ws)

    proxy = BonsaiNpuWireProxy(upstream_port=npu_port, listen_port=proxy_port, wire_log=traces / "bonsai-wire.jsonl", disable_think=True)
    proxy.start()

    round_prompts = [
        (
            "You are building an original Crystalis-like top-down Action-RPG with Islamic Golden Age themes (girih/zellige geometry, qandil lanterns, astrolabe, qanat aqueducts, amanah/shura/hikma, Maqam Hijaz chimes) and Zelda secrets from scratch.\n"
            "IMPORTANT FOR NPU SPEED: Do NOT call `list_skills` or `read_skill` in Round 1. Keep EVERY file compact & minified (<750 tokens per `write_file` call!) and write ONE file per turn so each NPU turn finishes fast!\n\n"
            "ROUND 1 EXACT STEPS:\n"
            "1. Call `write_file(path='data/world_rooms.json', content=...)` with COMPACT single-line/terse valid JSON (<700 tokens):\n"
            "   {\"title\": str, \"start\": {\"room\": \"courtyard_astrolabe\", \"x\": 2, \"y\": 6}, \"rooms\": [...]}\n"
            "   Build 4-5 connected rooms (`courtyard_astrolabe`, `date_palm_oasis`, `sanctum_east_wind`, `qanat_aqueduct`, `lantern_cloister`).\n"
            "   Each room has: `id`, `title`, `region`, `biome`, `grid` (12 strings of EXACT length 16 using `.` `#` `~` `C` `F` `R` `D` `G` `B`), `exits` (`{x,y,targetRoom,targetX,targetY}` where targetX/targetY MUST land on `.` or `D`!), `npcs`, `enemies` (include >=1 boss with `boss: true`, `rewardBlade: \"water\"`), `chests` (hidden chests with `revealFlag` / `requiresSecret` awarding `flame` and `resonance`), `secrets` (>=3 distinct kinds: `cracked_wall`, `ice_bridge` req `water`, `brazier_puzzle` req `flame`).\n"
            "2. Call `write_file(path='index.html', content=...)` (compact ~25 lines: `<canvas id=\"game\" width=\"512\" height=\"384\"></canvas><script src=\"./src/engine.js\"></script>`).\n"
            "3. Call `write_file(path='src/engine.js', content=...)` (compact ~110 lines vanilla JS, <800 tokens): fetches `./data/world_rooms.json` with immediate fallback rendering on frame 1 (0 JS/HTTP errors!), draws colorful girih/zellige tiles (>=12 colors) + HUD (HP/MP/Charge/Blades/Secrets), moves player visibly on `ArrowRight`/`d`/`ArrowLeft`/`a`/`ArrowUp`/`w`/`ArrowDown`/`s`, charges blade on `Space` hold and fires bright elemental beam/slash on release (visible pixel diff!), switches blades on `1`-`4`, interacts on `e`, WebAudio Maqam Hijaz chimes.\n"
            "4. Call `run_benchmark()` (runs real headless Chrome CDP + World BFS!) and fix every reported issue!"
        ),
        (
            "ROUND 2 GOAL: First call `run_benchmark()` to inspect exact scores and missing tracks. Do NOT re-read skills you already read.\n"
            "Write ALL missing LudoJinn Track B contract files via `write_file`:\n"
            "- `data/sprites.json`: `{\"player_wayfarer\": {\"width\":12,\"height\":12,\"symbols\":[\".\",\"K\",\"W\",\"T\",\"G\",\"S\"],\"anchor\":[6,8],\"pixels\":[12 strings of len 12, every symbol used >=1 time, all non-'.' pixels 4-connected, row 8 col 6 opaque],\"origin\":[6,8],\"filter\":\"nearest\"}}`\n"
            "- `data/characters.json`: `[{\"inputs\":{\"name\":\"Maryam al-Asturlabi\",\"allowed_roles\":[\"astronomer\",\"guide\",\"artisan\"],\"prop\":\"brass astrolabe\",\"trade\":\"astrolabe crafting\",\"pressure\":\"shifted wind seals\",\"stakeholders\":[\"canal engineers\",\"caravan elders\",\"observatory scribes\"]},\"artifact\":{\"name\":\"Maryam al-Asturlabi\",\"role\":\"astronomer\",\"silhouette\":\"...mentions brass astrolabe...\",\"goal\":\"...mentions astrolabe crafting and shifted wind seals...\",\"voice\":\"...\",\"counterpart\":\"canal engineers\"}}]`\n"
            "- `data/encounters_contracts.json` (and `data/encounters.json`): `{\"enc_maryam\":{\"inputs\":{\"speaker\":\"Maryam al-Asturlabi\",\"prop\":\"brass astrolabe\",\"rooms\":[\"courtyard_astrolabe\",\"date_palm_oasis\"]},\"artifact\":{\"speaker\":\"Maryam al-Asturlabi\",\"line\":\"...mentions brass astrolabe...\",\"options\":[{\"label\":\"...\",\"reaction\":\"...\",\"trust_delta\":1,\"next_room\":\"courtyard_astrolabe\"},{\"label\":\"...\",\"reaction\":\"...\",\"trust_delta\":-1,\"next_room\":\"date_palm_oasis\"}]}}}`\n"
            "- `data/humanities.json`: `[{\"inputs\":{\"groups\":[\"wayfarers\",\"canal_engineers\",\"caravan_elders\"]},\"artifact\":{\"stakeholders\":[\"wayfarers\",\"canal_engineers\",\"caravan_elders\"],\"mechanic\":\"...mentions token...\",\"dynamic\":\"...\",\"interpretation\":\"...\",\"counterfactual\":\"...mentions wait...\",\"playtest\":\"...\"}}]` (all 5 prose values distinct, 12..240 chars, >=3 words)\n"
            "- `data/balance_math.json`: `{\"loot_tables\":[{\"id\":\"<id>\",\"draws\":<n>,\"charm_probability\":\"<p>\",\"at_least_one\":\"<exact reduced fraction 1-(1-p)^n>\",\"mean_shards\":\"<exact reduced fraction 4*n*p>\"}],\"combat_economy\":{\"boss_hp\":<int>,\"max_turns\":<int>,\"stamina_cap\":<int>,\"regen_per_turn\":<int>,\"weapon_dmg\":<int>,\"stamina_cost\":<int>,\"drop_prob\":\"<reduced fraction>\",\"gold_reward\":<int>,\"ev_gold_band\":[<lo>,<hi>]}}` (satisfy `stamina_cost >= regen+2`, `attacks*weapon_dmg >= boss_hp`, `1 <= weapon_dmg <= boss_hp//3`, `lo <= drop_prob*gold_reward <= hi`)\n"
            "- `data/debug_and_perf.json`: `{\"frame_budget_us\":16660,\"cooldown_case\":{\"inputs\":{\"start_hp\":24,\"damage\":4,\"cooldown_frames\":28,\"contacts\":[10,20,37,38,65,66]},\"artifact\":{\"write_cooldown_at\":\"accepted_contact\",\"blocked_when\":\"frame_lt_ready\",\"hp_trace\":[<compute exact int HP after each contact>]}}}`\n"
            "Compute every formula and original Islamic Golden Age character/encounter inductively, fix any Chrome or world issues, and call `run_benchmark()`!"
        ),
        (
            "ROUND 3 GOAL: Call `run_benchmark()` first to inspect all 4 tracks.\n"
            "Polish `index.html`, `src/engine.js`, and `data/world_rooms.json` so all 4 tracks pass and human playtesting feels crisp: vivid girih tiles, pixel sprites from `data/sprites.json`, Lv1-Lv3 charge beams, Astrolabe secret chimes, SweepWeave NPC dialogue from `data/encounters.json`, and minimap (`M`). Call `run_benchmark()` to verify!"
        ),
    ]

    try:
        for rd in range(1, rounds + 1):
            led_p = run_dir / "arm_ledger.json"
            if led_p.exists():
                cur = json.loads(led_p.read_text(encoding="utf-8")).get("latest_eval", {})
                if cur.get("all_core_tracks_pass") and float(cur.get("core_benchmark_100", 0)) >= 92.0 and rd > 2:
                    print(f"[Bonsai 2.5 NPU + Goose] Already at {cur['core_benchmark_100']}/100 -> stopping cleanly.", flush=True)
                    break

            set_worker_status(arm, {"phase": f"round_{rd}/{rounds}", "hardware": "AMD XDNA2 NPU (RAM, 0 MiB VRAM)", "runtime": "Goose CLI 1.53.0"})
            print(f"\n[NPU | Bonsai 2.5 27B + Goose] Starting Round {rd}/{rounds}...", flush=True)

            prompt_p = run_dir / f"prompt_r{rd:02d}.txt"
            prompt_p.write_text(round_prompts[min(rd - 1, len(round_prompts) - 1)] + "\n", encoding="utf-8")

            ext_cmd = (
                f"qandil:{sys.executable} -u {BENCH_MCP} "
                f"--workspace {ws} --run-dir {run_dir} --arm-name {arm} "
                f"--mode \"Bonsai 2.5 27B NPU (RAM) + Goose 1.53\" "
                f"--trace-log {traces / 'mcp_trace.jsonl'}"
            )
            env = {
                **os.environ,
                "OPENAI_HOST": f"http://127.0.0.1:{proxy_port}",
                "OPENAI_BASE_PATH": "v1/chat/completions",
                "OPENAI_API_KEY": "local-npu",
                "GOOSE_DISABLE_KEYRING": "1",
            }
            cmd = [
                str(GOOSE_EXE), "run",
                "--no-session",
                "--no-profile",
                "--provider", "openai",
                "--model", "bonsai-2.5:27b-mtp",
                "--with-extension", ext_cmd,
                "--max-turns", str(max_turns_per_round),
                "--max-tool-repetitions", "3",
                "--output-format", "stream-json",
                "--debug",
                "--stats",
                "-i", str(prompt_p),
            ]
            stream_out = traces / f"goose_stream_r{rd:02d}.jsonl"
            stderr_out = traces / f"goose_r{rd:02d}.stderr.log"
            t0 = time.perf_counter()
            with stream_out.open("wb") as so, stderr_out.open("wb") as se:
                proc = subprocess.run(cmd, cwd=ws, env=env, stdout=so, stderr=se)
            dt = round(time.perf_counter() - t0, 1)
            commit_workspace_if_dirty(ws, f"Bonsai 2.5 NPU + Goose round {rd:02d}")

            # Authoritative post-round benchmark evaluation
            subprocess.run(
                [sys.executable, "-u", str(VERIFY_GATE), str(ws), "--run-dir", str(run_dir), "--arm-name", arm, "--mode", "Bonsai 2.5 27B NPU (RAM) + Goose 1.53"],
                check=False, stdout=subprocess.DEVNULL,
            )
            ev = json.loads(led_p.read_text(encoding="utf-8")).get("latest_eval", {}) if led_p.exists() else {}
            print(
                f"[NPU | Bonsai 2.5 27B + Goose] Round {rd}/{rounds} done in {dt}s (rc={proc.returncode}) -> "
                f"core={ev.get('core_benchmark_100', 0)}/100 total={ev.get('total_score', 0)}",
                flush=True,
            )
            set_worker_status(arm, {"phase": f"completed_round_{rd}", "core_100": ev.get("core_benchmark_100", 0), "total": ev.get("total_score", 0)})
    finally:
        proxy.stop()

    return json.loads((run_dir / "arm_ledger.json").read_text(encoding="utf-8")) if (run_dir / "arm_ledger.json").exists() else {}


def write_comparison_summary():
    comp = {"updated_utc": datetime.now(timezone.utc).isoformat(), "arms": {}}
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir()):
            lp = d / "arm_ledger.json"
            if not lp.exists():
                continue
            data = json.loads(lp.read_text(encoding="utf-8"))
            ev = data.get("latest_eval", {})
            tr_dir = d / "traces"
            trace_files = sorted(p.name for p in tr_dir.iterdir() if p.is_file()) if tr_dir.exists() else []
            comp["arms"][d.name] = {
                "mode": data.get("mode"),
                "verifications": len(data.get("steps", [])),
                "core_benchmark_100": ev.get("core_benchmark_100", 0.0),
                "richness_bonus": ev.get("richness_bonus", 0.0),
                "total_score": ev.get("total_score", 0.0),
                "all_core_tracks_pass": ev.get("all_core_tracks_pass", False),
                "track_scores": {k: v.get("score", 0.0) for k, v in ev.get("tracks", {}).items()},
                "trace_files": trace_files,
                "paid_usd_spent": 0.0,
            }
    SUMMARY_JSON.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--inky-iterations", type=int, default=16)
    ap.add_argument("--bonsai-turns", type=int, default=18)
    ap.add_argument("--inky-url", default="http://127.0.0.1:18097/v1/")
    ap.add_argument("--bonsai-npu-port", type=int, default=52625)
    ap.add_argument("--only", choices=["both", "inky", "bonsai"], default="both")
    args = ap.parse_args()

    print("=== SIMULTANEOUS DUAL-SILICON GOOSE + POCKET GOBLIN BENCHMARK ===", flush=True)
    print(f"  RTX 5080 GPU      -> Inkling-2-Mini ({args.inky_url}) + Pocket Goblin ({GOBLIN_GDK})", flush=True)
    print(f"  AMD XDNA2 NPU/RAM -> Bonsai 2.5 27B MTP (127.0.0.1:{args.bonsai_npu_port}, 0 MiB VRAM) + Goose ({GOOSE_EXE})", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = []
        if args.only in ("both", "inky"):
            futs.append(("inky", pool.submit(run_inky_gpu_pocket_goblin, args.rounds, args.inky_iterations, args.inky_url)))
        if args.only in ("both", "bonsai"):
            futs.append(("bonsai", pool.submit(run_bonsai_npu_goose, args.rounds, args.bonsai_turns, args.bonsai_npu_port)))
        for label, fut in futs:
            try:
                fut.result()
            except Exception as exc:
                print(f"[ERROR] Worker {label} crashed: {exc}", flush=True)

    write_comparison_summary()
    print(f"\n[SIMULTANEOUS BENCHMARK COMPLETE] Summary -> {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
