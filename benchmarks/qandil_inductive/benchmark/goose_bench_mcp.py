"""Compact, workspace-jailed MCP 2025-06-18 stdio server for Goose CLI agent runs.

Designed specifically so local models (including Bonsai 2.5 27B on XDNA2 NPU with 8K ctx)
spend minimal tokens on tool schemas while gaining full access to:
  - LudoJinn + Crystalis/Zelda/Islamic skill cards (`list_skills`, `read_skill`)
  - Workspace-jailed file I/O (`list_files`, `read_file`, `write_file`, `patch_file`)
  - Live headless Chrome CDP + LudoJinn + World BFS benchmark verifier (`run_benchmark`)

Every JSON-RPC tool invocation and result is logged verbatim to `<trace_log>` JSONL!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

BENCH_ROOT = Path(r"<QANDIL_BENCH_ROOT>")
SKILLS_DIR = BENCH_ROOT / "skills"
VERIFY_GATE = BENCH_ROOT / "benchmark" / "goose_verify_gate.py"


class BenchMCPServer:
    def __init__(self, workspace: Path, run_dir: Path, arm_name: str, mode: str, trace_log: Path):
        self.workspace = workspace.resolve()
        self.run_dir = run_dir.resolve()
        self.arm_name = arm_name
        self.mode = mode
        self.trace_log = trace_log.resolve()
        self.read_skills: set[str] = set()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.trace_log.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, event: dict):
        with self.trace_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), **event}, ensure_ascii=False) + "\n")

    def _safe_path(self, rel: str) -> Path:
        clean = str(rel).replace("\\", "/").lstrip("/")
        if not clean or ".." in Path(clean).parts or ":" in clean:
            raise ValueError(f"Illegal workspace path: {rel}")
        dst = (self.workspace / clean).resolve()
        if not str(dst).startswith(str(self.workspace)):
            raise ValueError(f"Path escapes workspace: {rel}")
        return dst

    def tools(self) -> list[dict]:
        return [
            {
                "name": "list_skills",
                "description": "List available LudoJinn and Crystalis/Zelda/Islamic skill cards.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "read_skill",
                "description": "Read a skill SKILL.md by name (e.g. crystalis_action_rpg, zelda_secrets_craft, islamic_golden_age_themes, art_assets, character_design, game_writing, game_design_humanities, game_design_math, debugging).",
                "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            },
            {
                "name": "list_files",
                "description": "List files currently in the game workspace.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "read_file",
                "description": "Read a workspace file (optionally bounded by start_line and max_lines).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "max_lines": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "write_file",
                "description": "Create or overwrite a file in the game workspace (e.g. index.html, src/engine.js, data/world_rooms.json, data/sprites.json, data/characters.json, data/encounters.json, data/encounters_contracts.json, data/humanities.json, data/balance_math.json, data/debug_and_perf.json).",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
            {
                "name": "patch_file",
                "description": "Replace one exact unique substring inside an existing workspace file.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                    "required": ["path", "old", "new"],
                },
            },
            {
                "name": "run_benchmark",
                "description": "Run the real headless Chrome CDP + LudoJinn 8-competency + Crystalis-Zelda World BFS benchmark evaluator on the workspace and return exact scores and diagnostics.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def call_tool(self, name: str, args: dict) -> dict:
        t0 = time.perf_counter()
        try:
            if name == "list_skills":
                names = sorted([p.name for p in SKILLS_DIR.iterdir() if p.is_dir() and (p / "SKILL.md").exists()])
                out = {"skills": names}
            elif name == "read_skill":
                sk = str(args["name"]).strip().replace("/", "").replace("\\", "")
                p = SKILLS_DIR / sk / "SKILL.md"
                if not p.exists():
                    raise FileNotFoundError(f"Unknown skill: {sk}")
                if sk in self.read_skills:
                    out = {
                        "skill": sk,
                        "already_read": True,
                        "already_read_skills": sorted(self.read_skills),
                        "hint": "You already read this skill earlier. Do NOT re-read skills; call write_file(...) or run_benchmark() now!",
                    }
                else:
                    self.read_skills.add(sk)
                    out = {"skill": sk, "content": p.read_text(encoding="utf-8")[:2600]}
            elif name == "list_files":
                files = []
                for p in sorted(self.workspace.rglob("*")):
                    if p.is_file() and ".git" not in p.parts:
                        files.append({"path": p.relative_to(self.workspace).as_posix(), "bytes": p.stat().st_size})
                out = {"files": files}
            elif name == "read_file":
                p = self._safe_path(args["path"])
                lines = p.read_text(encoding="utf-8").splitlines()
                s = max(1, int(args.get("start_line", 1)))
                m = max(1, min(300, int(args.get("max_lines", 120))))
                chunk = lines[s - 1 : s - 1 + m]
                out = {"path": args["path"], "start_line": s, "total_lines": len(lines), "content": "\n".join(chunk)}
            elif name == "write_file":
                p = self._safe_path(args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                content = str(args["content"])
                p.write_text(content, encoding="utf-8")
                out = {"written": p.relative_to(self.workspace).as_posix(), "bytes": len(content.encode("utf-8"))}
            elif name == "patch_file":
                p = self._safe_path(args["path"])
                text = p.read_text(encoding="utf-8")
                old, new = str(args["old"]), str(args["new"])
                cnt = text.count(old)
                if cnt != 1:
                    raise ValueError(f"patch_file expected 1 match for old string, found {cnt}")
                updated = text.replace(old, new, 1)
                p.write_text(updated, encoding="utf-8")
                out = {"patched": p.relative_to(self.workspace).as_posix(), "bytes": len(updated.encode("utf-8"))}
            elif name == "run_benchmark":
                res = subprocess.run(
                    [
                        sys.executable, "-u", str(VERIFY_GATE),
                        str(self.workspace),
                        "--run-dir", str(self.run_dir),
                        "--arm-name", self.arm_name,
                        "--mode", self.mode,
                    ],
                    capture_output=True, text=True, timeout=90,
                )
                try:
                    out = json.loads(res.stdout)
                except Exception:
                    out = {"returncode": res.returncode, "stdout": res.stdout[-2000:], "stderr": res.stderr[-1000:]}
            else:
                raise ValueError(f"Unknown tool: {name}")

            dt = round(time.perf_counter() - t0, 3)
            self._log({"event": "tool_call", "tool": name, "args_summary": {k: (v[:160] + "..." if isinstance(v, str) and len(v) > 160 else v) for k, v in args.items()}, "elapsed_s": dt, "is_error": False, "result": out if name == "run_benchmark" else {"ok": True}})
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 3)
            err = {"error": str(exc)}
            self._log({"event": "tool_call", "tool": name, "elapsed_s": dt, "is_error": True, "error": str(exc)})
            return {"content": [{"type": "text", "text": json.dumps(err, ensure_ascii=False)}], "isError": True}

    def serve_stdio(self):
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            req_id = msg.get("id")
            method = msg.get("method", "")
            params = msg.get("params") or {}
            if method == "initialize":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "qandil-bench-mcp", "version": "1.0.0"},
                    },
                }
            elif method in ("notifications/initialized", "notifications/cancelled"):
                continue
            elif method == "tools/list":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tools()}}
            elif method == "tools/call":
                res = self.call_tool(params.get("name", ""), params.get("arguments") or {})
                resp = {"jsonrpc": "2.0", "id": req_id, "result": res}
            elif method == "ping":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
            else:
                if req_id is None:
                    continue
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--trace-log", type=Path, required=True)
    args = ap.parse_args()
    srv = BenchMCPServer(args.workspace, args.run_dir, args.arm_name, args.mode, args.trace_log)
    srv.serve_stdio()


if __name__ == "__main__":
    main()
