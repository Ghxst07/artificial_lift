"""AL-Spine agent: Claude Code CLI in headless mode, grounded on the AL-Spine MCP tools.

    python -m alspine.agent "Does W13 need lift, and which method?"
    python -m alspine.agent --resume <session_id> "what if water cut goes to 70%?"

The agent may only call mcp__alspine__* tools (built-in tools are disabled), so every
number it reports comes from the engine and carries a receipt ID.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MCP_CONFIG = ROOT / ".mcp.json"
SYSTEM_PROMPT = (ROOT / "agent" / "system_prompt.md")


def build_command(prompt: str, resume: str | None = None, model: str | None = None, max_turns: int = 25,
                  stream: bool = True) -> list[str]:
    claude = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"
    cmd = [claude, "-p", prompt,
           "--mcp-config", str(MCP_CONFIG), "--strict-mcp-config",
           "--allowedTools", "mcp__alspine",
           "--tools", "",                       # no built-in tools: engine tools only
           "--append-system-prompt", SYSTEM_PROMPT.read_text(),
           "--max-turns", str(max_turns),
           "--output-format", "stream-json" if stream else "json"]
    if stream:
        cmd.append("--verbose")
    if resume:
        cmd += ["--resume", resume]
    if model:
        cmd += ["--model", model]
    return cmd


def ask(prompt: str, resume: str | None = None, model: str | None = None, on_event=None, timeout: int = 600) -> dict:
    """Run one agent turn. Returns answer text, tool calls (name, input), session id, cost and receipts cited."""
    cmd = build_command(prompt, resume, model)
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(ROOT))
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    tool_calls, answer, session, cost, err = [], "", None, None, None
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if on_event:
                on_event(ev)
            t = ev.get("type")
            if t == "system" and ev.get("subtype") == "init":
                session = ev.get("session_id")
                tools = [x for x in ev.get("tools", []) if x.startswith("mcp__alspine")]
                status = {s.get("name"): s.get("status") for s in ev.get("mcp_servers", [])}
                if status.get("alspine") not in (None, "connected"):
                    err = f"MCP server status: {status}"
            elif t == "assistant":
                for blk in ev.get("message", {}).get("content", []):
                    if blk.get("type") == "tool_use":
                        tool_calls.append({"tool": blk["name"].replace("mcp__alspine__", ""), "input": blk.get("input", {})})
            elif t == "result":
                answer = ev.get("result", "")
                session = ev.get("session_id", session)
                cost = ev.get("total_cost_usd")
                if ev.get("is_error"):
                    err = answer or ev.get("subtype")
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        err = "agent timed out"
    stderr = proc.stderr.read() if proc.stderr else ""
    if proc.returncode not in (0, None) and not err:
        err = stderr.strip()[-1000:] or f"claude exited with {proc.returncode}"
    import re
    cited = sorted(set(re.findall(r"R-[0-9a-f]{6}", answer or "")))
    return {"answer": answer, "tool_calls": tool_calls, "session_id": session, "cost_usd": cost,
            "receipts_cited": cited, "error": err}


def main():
    ap = argparse.ArgumentParser(description="Ask the AL-Spine agent (Claude Code headless + AL-Spine MCP tools)")
    ap.add_argument("prompt", nargs="+")
    ap.add_argument("--resume", help="continue a previous agent session")
    ap.add_argument("--model")
    ap.add_argument("--show-command", action="store_true")
    a = ap.parse_args()
    prompt = " ".join(a.prompt)
    if a.show_command:
        print(" ".join(json.dumps(c) if " " in c or not c else c for c in build_command(prompt, a.resume, a.model)))
        return

    def show(ev):
        if ev.get("type") == "assistant":
            for blk in ev["message"].get("content", []):
                if blk.get("type") == "tool_use":
                    print(f"  -> {blk['name'].replace('mcp__alspine__', '')}({json.dumps(blk.get('input', {}))})", file=sys.stderr)

    r = ask(prompt, a.resume, a.model, on_event=show)
    if r["error"]:
        print(f"[agent error] {r['error']}", file=sys.stderr)
    print(r["answer"])
    print(f"\n[session {r['session_id']} | tools {len(r['tool_calls'])} | receipts {', '.join(r['receipts_cited'])} | cost ${r['cost_usd']}]",
          file=sys.stderr)


if __name__ == "__main__":
    main()
