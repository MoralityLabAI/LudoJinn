"""Resumable, cached heterogeneous model backends & exact contract verifiers for QANDIL-GYM-03.

Supports:
  - Free-tier Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, $0.00 verified)
  - Local Ternary-Bonsai-2.5-27B-PTQ1_0 (base or + LudoJinn Stage-3 arm_6 LoRA) on CPU (-ngl 0)
    or GPU (respecting external GPU ownership automatically — never interrupts active GPU jobs!)
  - Pocket Goblin reusable repair-skill memory (strictly trained on `train` roots only)
"""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gamejinn.verify import (  # noqa: E402
    character as v_char,
    encounter as v_enc,
    hit_checks as v_hit,
    parse as v_parse,
    rational as v_rat,
    reading as v_read,
    sprite as v_sprite,
)

FREE_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_LLAMA_SERVER = Path(os.environ.get("QANDIL_LLAMA_SERVER", "llama-server"))
DEFAULT_BONSAI_GGUF = Path(os.environ.get("QANDIL_BONSAI_GGUF", "models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
DEFAULT_BONSAI_LORA = Path(os.environ.get("QANDIL_BONSAI_LORA", "checkpoints/arm_6_verifier_iterative/adapter.gguf"))
DEFAULT_KEY_FILE = Path(os.environ.get("TINKER_API_KEY_FILE", "secrets/tinker_api_key.txt"))


def _cache_key(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite persistent response cache for resumable zero-waste experimentation."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS responses (
                req_hash TEXT PRIMARY KEY,
                backend TEXT NOT NULL,
                model_id TEXT NOT NULL,
                adapter_id TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                generated_tokens INTEGER NOT NULL,
                wall_s REAL NOT NULL,
                response_text TEXT NOT NULL,
                created_utc REAL NOT NULL
            )"""
        )
        self.conn.commit()

    def get(self, req_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT backend, model_id, adapter_id, prompt_tokens, generated_tokens, wall_s, response_text FROM responses WHERE req_hash=?",
                (req_hash,),
            ).fetchone()
        if not row:
            return None
        return {
            "backend": row[0],
            "model_id": row[1],
            "adapter_id": row[2],
            "prompt_tokens": int(row[3]),
            "generated_tokens": int(row[4]),
            "wall_s": float(row[5]),
            "text": row[6],
            "cached": True,
        }

    def put(self, req_hash: str, *, backend: str, model_id: str, adapter_id: str, prompt_tokens: int, generated_tokens: int, wall_s: float, text: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?,?,?)",
                (req_hash, backend, model_id, adapter_id, int(prompt_tokens), int(generated_tokens), float(wall_s), text, time.time()),
            )
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def extract_json_dict(text: str) -> dict[str, Any] | None:
    obj = v_parse(text)
    if isinstance(obj, dict):
        return obj
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.M)
    obj = v_parse(cleaned)
    if isinstance(obj, dict):
        return obj
    i = text.find("{")
    j = text.rfind("}")
    if i != -1 and j > i:
        obj = v_parse(text[i : j + 1])
        if isinstance(obj, dict):
            return obj
    return None


def gpu_is_busy_external() -> tuple[bool, dict[str, Any]]:
    """Inspect RTX 5080 telemetry; return True if another job holds the GPU or EC power cap is active."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,enforced.power.limit,pstate", "--format=csv,noheader,nounits"],
            text=True, timeout=8,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        info = {
            "gpu_name": parts[0],
            "vram_used_mib": float(parts[1]),
            "vram_total_mib": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
            "power_draw_w": float(parts[4]),
            "enforced_power_limit_w": float(parts[5]),
            "pstate": parts[6],
        }
        busy = info["vram_used_mib"] > 7500.0
        return busy, info
    except Exception as exc:
        return True, {"error": str(exc)}


class FreeInkyBackend:
    """Strictly $0.00 Free-Tier Inkling-2-Mini backend with persistent SQLite caching."""

    def __init__(self, cache_db: Path, *, key_file: Path = DEFAULT_KEY_FILE, reasoning_effort: float = 0.2):
        self.cache = ResponseCache(cache_db)
        self.key_file = key_file
        self.reasoning_effort = reasoning_effort
        self._client_lock = threading.Lock()
        self._tinker = None
        self._svc = None
        self._tok = None
        self._sampler = None
        self.live_calls = 0
        self.live_prompt_tokens = 0
        self.live_generated_tokens = 0

    def _ensure_client(self) -> None:
        if self._sampler is not None:
            return
        with self._client_lock:
            if self._sampler is not None:
                return
            import tinker
            from gamejinn.inkling_tokenizer import InklingTokenizer

            key = self.key_file.read_text(encoding="utf-8-sig").strip()
            self._tinker = tinker
            self._svc = tinker.ServiceClient(api_key=key)
            self._tok = InklingTokenizer(tinker, self.reasoning_effort)
            self._sampler = self._svc.create_sampling_client(base_model=FREE_BASE_MODEL).result()

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 2048, tag: str = "") -> dict[str, Any]:
        req_obj = {"v": "qg03", "model": FREE_BASE_MODEL, "effort": self.reasoning_effort, "max_tokens": max_tokens, "tag": tag, "messages": messages}
        rh = _cache_key(req_obj)
        hit = self.cache.get(rh)
        if hit is not None:
            return hit
        self._ensure_client()
        prompt = self._tok.sample_prompt(messages)
        ptok = int(prompt.length)
        params = self._tinker.SamplingParams(max_tokens=max_tokens, temperature=0.2, stop=self._tok.stop())
        t0 = time.perf_counter()
        seq = None
        last_err = None
        for att in range(4):
            try:
                seq = self._sampler.sample(prompt, 1, params).result().sequences[0]
                break
            except Exception as exc:
                last_err = exc
                time.sleep(min(15.0, 2.0 ** att))
        wall_s = round(time.perf_counter() - t0, 3)
        if seq is None:
            return {
                "backend": "free_inky",
                "model_id": FREE_BASE_MODEL,
                "adapter_id": "none",
                "prompt_tokens": ptok,
                "generated_tokens": 0,
                "wall_s": wall_s,
                "text": "",
                "cached": False,
                "error": str(last_err),
            }
        text = self._tok.decode(seq.tokens)
        ctok = len(seq.tokens)
        self.live_calls += 1
        self.live_prompt_tokens += ptok
        self.live_generated_tokens += ctok
        self.cache.put(
            rh, backend="free_inky", model_id=FREE_BASE_MODEL, adapter_id="none",
            prompt_tokens=ptok, generated_tokens=ctok, wall_s=wall_s, text=text,
        )
        return {
            "backend": "free_inky",
            "model_id": FREE_BASE_MODEL,
            "adapter_id": "none",
            "prompt_tokens": ptok,
            "generated_tokens": ctok,
            "wall_s": wall_s,
            "text": text,
            "cached": False,
        }

    def close(self) -> None:
        try:
            if self._svc is not None:
                self._svc.close("success").result()
        except Exception:
            pass
        self.cache.close()


class LocalBonsaiBackend:
    """Local Ternary-Bonsai-2.5-27B-PTQ1_0 server (base or + arm_6 LoRA), CPU-safe (-ngl 0) when GPU is busy."""

    def __init__(
        self,
        cache_db: Path,
        *,
        use_lora: bool = True,
        port: int = 18873,
        force_cpu: bool = True,
        llama_server: Path = DEFAULT_LLAMA_SERVER,
        gguf_path: Path = DEFAULT_BONSAI_GGUF,
        lora_path: Path = DEFAULT_BONSAI_LORA,
    ):
        self.cache = ResponseCache(cache_db)
        self.use_lora = use_lora
        self.port = port
        self.force_cpu = force_cpu
        self.llama_server = llama_server
        self.gguf_path = gguf_path
        self.lora_path = lora_path
        self.model_id = "Ternary-Bonsai-2.5-27B-PTQ1_0"
        self.adapter_id = "arm_6_verifier_iterative" if use_lora else "base_no_adapter"
        self.proc: subprocess.Popen | None = None
        self.device_mode = "cpu_ngl0"
        self._start_lock = threading.Lock()
        self.n_parallel = 8

    def _start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        with self._start_lock:
            if self.proc is not None and self.proc.poll() is None:
                return
            busy, _ = gpu_is_busy_external()
            use_gpu = (not self.force_cpu) and (not busy)
            self.device_mode = "rtx5080_ngl99_np8" if use_gpu else "cpu_ngl0"
            cmd = [
                str(self.llama_server),
                "-m", str(self.gguf_path),
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "-ngl", "99" if use_gpu else "0",
                "--load-mode", "none",
                "-t", "10",
                "-np", str(self.n_parallel if use_gpu else 1),
                "--ctx-size", str(1024 * self.n_parallel if use_gpu else 2048),
                "-ctk", "q8_0",
                "-ctv", "q8_0",
                "-fa", "on",
                "--jinja",
                "--reasoning", "off",
                "--reasoning-budget", "0",
                "--no-warmup",
            ]
            if self.use_lora:
                cmd.extend(["--lora", str(self.lora_path)])
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(180):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                        if r.status == 200:
                            return
                except Exception:
                    time.sleep(0.5)
            raise RuntimeError(f"LocalBonsaiBackend failed to become healthy on port {self.port}")

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 320, tag: str = "") -> dict[str, Any]:
        req_obj = {
            "v": "qg03", "model": self.model_id, "adapter": self.adapter_id,
            "max_tokens": max_tokens, "tag": tag, "messages": messages,
        }
        rh = _cache_key(req_obj)
        hit = self.cache.get(rh)
        if hit is not None:
            return hit
        self._start()
        t0 = time.perf_counter()
        body = json.dumps({
            "model": self.adapter_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.1,
            "seed": 523,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=420) as r:
                data = json.loads(r.read().decode("utf-8"))
            wall_s = round(time.perf_counter() - t0, 3)
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            u = data.get("usage", {})
            ptok = int(u.get("prompt_tokens", 0))
            ctok = int(u.get("completion_tokens", 0))
            self.cache.put(
                rh, backend=f"local_bonsai_{self.device_mode}", model_id=self.model_id,
                adapter_id=self.adapter_id, prompt_tokens=ptok, generated_tokens=ctok,
                wall_s=wall_s, text=txt,
            )
            return {
                "backend": f"local_bonsai_{self.device_mode}",
                "model_id": self.model_id,
                "adapter_id": self.adapter_id,
                "prompt_tokens": ptok,
                "generated_tokens": ctok,
                "wall_s": wall_s,
                "text": txt,
                "cached": False,
            }
        except Exception as exc:
            return {
                "backend": f"local_bonsai_{self.device_mode}",
                "model_id": self.model_id,
                "adapter_id": self.adapter_id,
                "prompt_tokens": 0,
                "generated_tokens": 0,
                "wall_s": round(time.perf_counter() - t0, 3),
                "text": "",
                "cached": False,
                "error": str(exc),
            }

    def stop_server(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        self.proc = None

    def close(self) -> None:
        self.stop_server()
        self.cache.close()


class PocketGoblinSkillMemory:
    """Distilled Pocket Goblin repair skill store (built ONLY from verified `train` root repairs)."""

    def __init__(self, skills_json: Path | None = None):
        self.skills: dict[str, list[dict[str, Any]]] = {}
        if skills_json and skills_json.exists():
            self.skills = json.loads(skills_json.read_text(encoding="utf-8"))

    def retrieve_hint(self, contract_kind: str, failure_tags: list[str]) -> str:
        cands = self.skills.get(contract_kind, [])
        if not cands:
            return ""
        fset = set(failure_tags)
        ranked = sorted(
            cands,
            key=lambda s: len(fset & set(s.get("failure_tags", []))),
            reverse=True,
        )
        top = ranked[0]
        return (
            f"POCKET GOBLIN VERIFIED REPAIR SKILL ({contract_kind}):\n"
            f"- Rule: {top.get('repair_rule', '')}\n"
            f"- Schema template: {json.dumps(top.get('verified_template', {}))}"
        )


# ---------------------------------------------------------------------------
# Strict Verifiers for QG-01 Contract Tasks across ALL 6 Genres
# ---------------------------------------------------------------------------

def verify_contract_task(contract_kind: str, spec: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Verify an agent's JSON output strictly against the deterministic contract verifier."""
    obj = extract_json_dict(raw_text)
    if obj is None:
        return {"passed": False, "failures": ["json_parse_error"], "parsed": False, "key_coverage": 0.0}

    failures: list[str] = []
    if contract_kind == "balance_math":
        try:
            p = Fraction(str(spec["charm_probability"]))
            n = int(spec["draws"])
            exp_alo = 1 - (1 - p) ** n
            if not v_rat(str(obj.get("at_least_one", "")), str(exp_alo)):
                failures.append("wrong_at_least_one_fraction")
            ce = spec["combat_economy"]
            sc = int(obj.get("stamina_cost", 0))
            wd = int(obj.get("weapon_dmg", 0))
            tot_s = ce["stamina_cap"] + (ce["max_turns"] - 1) * ce["regen_per_turn"]
            att = min(ce["max_turns"], tot_s // max(1, sc))
            if sc < ce["min_stamina_cost"]:
                failures.append("stamina_cost_too_low")
            if att * wd < ce["boss_hp"]:
                failures.append("insufficient_total_damage")
            if not (1 <= wd <= ce["max_weapon_dmg"]):
                failures.append("weapon_dmg_out_of_band")
            ev = Fraction(str(ce["drop_prob"])) * ce["gold_reward"]
            if not v_rat(str(obj.get("expected_gold", "")), str(ev)):
                failures.append("wrong_expected_gold_fraction")
        except Exception as exc:
            failures.append(f"math_eval_error:{exc}")
        req_keys = ("at_least_one", "stamina_cost", "weapon_dmg", "expected_gold")
    elif contract_kind == "debugging_cooldown":
        cd = int(spec["cooldown_ms"])
        exp_ts = list(spec["expected_accepted_timestamps"])
        got_ts = obj.get("accepted_timestamps")
        if got_ts != exp_ts:
            failures.append("wrong_accepted_timestamps")
        if int(obj.get("cooldown_ms", -1)) != cd:
            failures.append("wrong_cooldown_ms")
        if not isinstance(obj.get("root_cause"), str) or len(obj.get("root_cause", "")) < 10:
            failures.append("missing_root_cause")
        req_keys = ("cooldown_ms", "accepted_timestamps", "root_cause")
    elif contract_kind == "art_sprite":
        pixels = obj.get("pixels")
        if not isinstance(pixels, list) or len(pixels) != spec["height"] or any(not isinstance(r, str) or len(r) != spec["width"] for r in pixels):
            failures.append("wrong_sprite_dimensions")
        else:
            palette_used = {ch for r in pixels for ch in r if ch != "."}
            missing_pal = [k for k in spec["required_palette_keys"] if k not in palette_used]
            if missing_pal:
                failures.append(f"missing_palette_keys:{','.join(missing_pal)}")
            ink = sum(1 for r in pixels for ch in r if ch != ".")
            frac = ink / (spec["width"] * spec["height"])
            if not (spec["min_ink_fraction"] <= frac <= spec["max_ink_fraction"]):
                failures.append("ink_fraction_out_of_bounds")
            # 4-connected ink check
            coords = {(x, y) for y, r in enumerate(pixels) for x, ch in enumerate(r) if ch != "."}
            if coords:
                seen = set()
                stack = [next(iter(coords))]
                while stack:
                    cx, cy = stack.pop()
                    if (cx, cy) in seen:
                        continue
                    seen.add((cx, cy))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        if (cx + dx, cy + dy) in coords and (cx + dx, cy + dy) not in seen:
                            stack.append((cx + dx, cy + dy))
                if len(seen) != len(coords):
                    failures.append("sprite_disconnected_components")
        req_keys = ("id", "pixels")
    elif contract_kind == "character":
        req_keys = tuple(spec["required_fields"])
        for k in req_keys:
            if not isinstance(obj.get(k), str) or len(obj.get(k, "").strip()) < 3:
                failures.append(f"missing_or_short_{k}")
        if obj.get("name") != spec["name"]:
            failures.append("wrong_character_name")
    elif contract_kind == "encounter_sweepweave":
        req_keys = ("id", "speaker", "line", "options")
        if obj.get("speaker") != spec["speaker"]:
            failures.append("wrong_speaker")
        opts = obj.get("options")
        if not isinstance(opts, list) or len(opts) < spec["min_options"]:
            failures.append("too_few_options")
        else:
            deltas = [int(o.get("trust_delta", 0)) for o in opts if isinstance(o, dict)]
            if not (any(d > 0 for d in deltas) and any(d < 0 for d in deltas)):
                failures.append("missing_trust_tradeoff")
            if any(not isinstance(o, dict) or not o.get("label") or not o.get("reaction") for o in opts):
                failures.append("malformed_option_fields")
    elif contract_kind == "genre_logic":
        # Genre-specific structured logic contract (sokoban / epistemic / economy / tactical / hybrid)
        req_keys = tuple(spec.get("required_keys", []))
        for k in req_keys:
            if k not in obj:
                failures.append(f"missing_{k}")
        for k, expected in (spec.get("exact_values") or {}).items():
            if isinstance(expected, str) and "/" in expected:
                if not v_rat(str(obj.get(k, "")), expected):
                    failures.append(f"wrong_rational_{k}")
            elif obj.get(k) != expected:
                failures.append(f"wrong_value_{k}")
    else:
        failures.append(f"unknown_contract_kind:{contract_kind}")
        req_keys = ()

    cov = sum(1 for k in req_keys if k in obj) / max(1, len(req_keys))
    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "parsed": True,
        "key_coverage": round(cov, 4),
        "obj": obj,
    }
