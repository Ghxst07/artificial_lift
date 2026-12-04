"""AL-Spine agent: a headless coding-agent CLI grounded on the AL-Spine MCP tools.

Three interchangeable backends drive the same MCP server (alspine.mcp_server) with the same
rules (agent/system_prompt.md):

    claude       Claude Code      claude -p ... --mcp-config .mcp.json        (built-in tools off)
    gemini       Gemini CLI       gemini -p ... (.gemini/settings.json)        (built-in tools off)
    antigravity  Antigravity CLI  agy -p ...    (.agents/mcp_config.json)      (sandboxed shell)

    python -m alspine.agent "Does W13 need lift, and which method?"
    python -m alspine.agent --backend gemini "What is wrong with W04?"
    python -m alspine.agent --backend antigravity --model <id from `agy models`> "..."
    python -m alspine.agent --resume <session_id> "what if water cut goes to 70%?"

Every backend returns the same dict: answer, tool_calls, session_id, cost_usd, usage,
receipts_cited, error, backend.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MCP_CONFIG = ROOT / ".mcp.json"                         # Claude Code
GEMINI_SETTINGS = ROOT / ".gemini" / "settings.json"    # Gemini CLI (project settings)
AGY_MCP_CONFIG = ROOT / ".agents" / "mcp_config.json"   # Antigravity CLI (project MCP config)
SYSTEM_PROMPT = ROOT / "agent" / "system_prompt.md"
SERVER = "alspine"
_PREFIXES = ("mcp__alspine__", "mcp_alspine_", "alspine__", "alspine/", "alspine.", "alspine_")


def tool_name(name: str) -> str:
    """Strip the per-CLI MCP prefix (mcp__alspine__x, mcp_alspine_x, alspine/x ...) -> x."""
    for p in _PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def _bin(env_var: str, name: str) -> str:
    return os.environ.get(env_var) or shutil.which(name) or name


def _with_rules(prompt: str, resume: str | None) -> str:
    """CLIs without an append-system-prompt flag get the rules in front of the first turn."""
    if resume:
        return prompt
    return f"<operating_rules>\n{SYSTEM_PROMPT.read_text()}\n</operating_rules>\n\nUser question: {prompt}"


# ------------------------------------------------------------------------------------- backends
class Backend:
    name = "base"
    label = ""
    bin_env = ""
    models: list[str] = []
    needs_pty_fallback = False

    def command(self, prompt, resume=None, model=None, max_turns=25):
        raise NotImplementedError

    def new_state(self):
        return {"answer": "", "chunks": [], "tool_calls": [], "session_id": None, "cost_usd": None,
                "usage": None, "error": None}

    def handle(self, ev: dict, st: dict):
        raise NotImplementedError


class ClaudeBackend(Backend):
    name, label, bin_env = "claude", "Claude Code", "CLAUDE_BIN"
    models = ["sonnet", "haiku", "opus"]

    def command(self, prompt, resume=None, model=None, max_turns=25):
        cmd = [_bin("CLAUDE_BIN", "claude"), "-p", prompt,
               "--mcp-config", str(MCP_CONFIG), "--strict-mcp-config",
               "--allowedTools", f"mcp__{SERVER}",
               "--tools", "",                       # no built-in tools: engine tools only
               "--append-system-prompt", SYSTEM_PROMPT.read_text(),
               "--max-turns", str(max_turns),
               "--output-format", "stream-json", "--verbose"]
        if resume:
            cmd += ["--resume", resume]
        if model:
            cmd += ["--model", model]
        return cmd

    def handle(self, ev, st):
        t = ev.get("type")
        if t == "system" and ev.get("subtype") == "init":
            st["session_id"] = ev.get("session_id")
            status = {s.get("name"): s.get("status") for s in ev.get("mcp_servers", [])}
            if status.get(SERVER) not in (None, "connected"):
                st["error"] = f"MCP server status: {status}"
        elif t == "assistant":
            for blk in ev.get("message", {}).get("content", []):
                if blk.get("type") == "tool_use":
                    st["tool_calls"].append({"tool": tool_name(blk["name"]), "input": blk.get("input", {})})
        elif t == "result":
            st["answer"] = ev.get("result", "")
            st["session_id"] = ev.get("session_id", st["session_id"])
            st["cost_usd"] = ev.get("total_cost_usd")
            st["usage"] = ev.get("usage")
            if ev.get("is_error"):
                st["error"] = st["answer"] or ev.get("subtype")


class GeminiBackend(Backend):
    """Gemini CLI headless. MCP server + `tools.core: []` (no built-in tools) live in .gemini/settings.json."""
    name, label, bin_env = "gemini", "Gemini CLI", "GEMINI_BIN"
    models = ["auto", "gemini-2.5-pro", "gemini-3.5-flash", "gemini-3.1-flash-lite"]   # `gemini --list-models`

    def command(self, prompt, resume=None, model=None, max_turns=25):
        cmd = [_bin("GEMINI_BIN", "gemini"), "-p", _with_rules(prompt, resume),
               "--output-format", "stream-json",
               "--allowed-mcp-server-names", SERVER,   # only the AL-Spine server
               "--approval-mode", "yolo",              # headless cannot prompt; only engine tools exist
               "--skip-trust"]                         # load the project .gemini/settings.json
        if resume:
            cmd += ["--resume", resume]
        if model:
            cmd += ["--model", model]
        return cmd

    def handle(self, ev, st):
        t = ev.get("type")
        if t == "init":
            st["session_id"] = ev.get("session_id")
        elif t == "message" and ev.get("role") == "assistant":
            st["chunks"].append(ev.get("content", ""))
        elif t == "tool_use":
            st["tool_calls"].append({"tool": tool_name(ev.get("tool_name", "")), "input": ev.get("parameters", {})})
        elif t == "result":
            st["answer"] = "".join(st["chunks"]).strip()
            st["usage"] = ev.get("stats")
            if ev.get("status") == "error":
                st["error"] = (ev.get("error") or {}).get("message", "error")
        elif t == "error" and not st["error"]:
            st["error"] = ev.get("message")


class AntigravityBackend(Backend):
    """Google Antigravity CLI (agy) headless. MCP server registered in .agents/mcp_config.json.

    agy has no switch to disable its built-in tools, so it runs with --sandbox (shell may only
    write under /tmp) and the operating rules tell it to use the AL-Spine tools only.
    Older agy builds print nothing when stdout is not a TTY; ask() then retries under a pty.
    """
    name, label, bin_env = "antigravity", "Antigravity CLI", "AGY_BIN"
    models = []           # use an id from `agy models`; blank = the CLI's selected model
    needs_pty_fallback = True

    def command(self, prompt, resume=None, model=None, max_turns=25):
        cmd = [_bin("AGY_BIN", "agy"), "-p", _with_rules(prompt, resume),
               "--output-format", "stream-json",
               "--dangerously-skip-permissions",      # headless cannot prompt; denied tools end the turn
               "--sandbox", "--add-dir", str(ROOT)]
        if resume:
            cmd += ["--conversation", resume]
        if model:
            cmd += ["--model", model]
        return cmd

    def handle(self, ev, st):
        kind = ev.get("event") or ev.get("type")
        if kind == "step_update":
            s = ev.get("step_update", {})
            st["session_id"] = s.get("conversation_id") or st["session_id"]
            key = s.get("step_index")
            if s.get("tool_name") and key not in st.setdefault("_seen", set()):
                st["_seen"].add(key)
                st["tool_calls"].append({"tool": tool_name(s["tool_name"]), "input": s.get("tool_input") or s.get("arguments") or {}})
            if s.get("text_delta") and s.get("step_type") == "agent_response":
                st["chunks"].append(s["text_delta"])
        elif kind == "result":
            r = ev.get("result", ev)
            st["answer"] = r.get("response") or "".join(st["chunks"]).strip()
            st["session_id"] = r.get("conversation_id", st["session_id"])
            st["usage"] = r.get("usage")
            if r.get("status") not in (None, "success", "completed", "ok", "SUCCESS", "COMPLETED") and r.get("error"):
                st["error"] = r.get("error")
            denied = r.get("denied_actions") or r.get("deniedActions")
            if denied:
                st["error"] = f"denied actions: {denied}"


BACKENDS = {b.name: b for b in (ClaudeBackend(), GeminiBackend(), AntigravityBackend())}


# ------------------------------------------------------------------------------------- runner
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


def _lines_pipe(cmd, env, timeout):
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            text=True, env=env)
    for line in proc.stdout:
        yield line
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    yield {"returncode": proc.returncode, "stderr": proc.stderr.read()}


def _lines_pty(cmd, env, timeout):
    """Run under a pseudo-terminal (for CLIs that only write to a TTY) and strip terminal codes."""
    import pty
    import select
    import time
    master, slave = pty.openpty()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=slave, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, env=env)
    os.close(slave)
    buf, t0 = b"", time.time()
    while True:
        if time.time() - t0 > timeout:
            proc.kill()
            raise subprocess.TimeoutExpired(cmd, timeout)
        r, _, _ = select.select([master], [], [], 0.5)
        if r:
            try:
                data = os.read(master, 65536)
            except OSError:
                data = b""
            if not data:
                break
            buf += data
            *done, buf = buf.split(b"\n")
            for raw in done:
                yield _ANSI.sub("", raw.decode("utf8", "replace")).replace("\r", "")
        elif proc.poll() is not None:
            break
    os.close(master)
    if buf:
        yield _ANSI.sub("", buf.decode("utf8", "replace")).replace("\r", "")
    proc.wait()
    yield {"returncode": proc.returncode, "stderr": proc.stderr.read().decode("utf8", "replace")}


def ask(prompt: str, resume: str | None = None, model: str | None = None, on_event=None, timeout: int = 600,
        backend: str = "claude") -> dict:
    """Run one agent turn on the chosen backend."""
    be = BACKENDS.get(backend or "claude")
    if be is None:
        return {"answer": "", "tool_calls": [], "session_id": None, "cost_usd": None, "usage": None,
                "receipts_cited": [], "error": f"unknown backend {backend!r}; choose from {list(BACKENDS)}",
                "backend": backend}
    cmd = be.command(prompt, resume, model)
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(ROOT))

    def run(lines_fn):
        st, n_json, rc, stderr = be.new_state(), 0, None, ""
        for line in lines_fn(cmd, env, timeout):
            if isinstance(line, dict):
                rc, stderr = line["returncode"], line["stderr"]
                continue
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_json += 1
            if on_event:
                on_event(be.name, ev)
            be.handle(ev, st)
        return st, n_json, rc, stderr

    try:
        st, n_json, rc, stderr = run(_lines_pipe)
        if n_json == 0 and rc == 0 and be.needs_pty_fallback:
            st, n_json, rc, stderr = run(_lines_pty)
    except FileNotFoundError:
        st, rc, stderr = be.new_state(), None, ""
        st["error"] = f"{be.label} not found: install it and log in (or set {be.bin_env})"
    except subprocess.TimeoutExpired:
        st, rc, stderr = be.new_state(), None, ""
        st["error"] = "agent timed out"
    if not st["answer"] and st["chunks"]:
        st["answer"] = "".join(st["chunks"]).strip()
    if rc not in (0, None) and not st["error"]:
        st["error"] = stderr.strip()[-1000:] or f"{be.name} exited with {rc}"
    cited = sorted(set(re.findall(r"R-[0-9a-f]{6}", st["answer"] or "")))
    return {"answer": st["answer"], "tool_calls": st["tool_calls"], "session_id": st["session_id"],
            "cost_usd": st["cost_usd"], "usage": st["usage"], "receipts_cited": cited, "error": st["error"],
            "backend": be.name}


def backends_info() -> list[dict]:
    out = []
    for b in BACKENDS.values():
        exe = b.command("x")[0]
        out.append({"name": b.name, "label": b.label, "models": b.models,
                    "installed": bool(shutil.which(exe) or Path(exe).exists())})
    return out


def main():
    ap = argparse.ArgumentParser(description="Ask the AL-Spine agent (headless CLI + AL-Spine MCP tools)")
    ap.add_argument("prompt", nargs="+")
    ap.add_argument("--backend", default=os.environ.get("ALSPINE_AGENT", "claude"), choices=list(BACKENDS))
    ap.add_argument("--resume", help="continue a previous agent session / conversation id")
    ap.add_argument("--model")
    ap.add_argument("--show-command", action="store_true")
    a = ap.parse_args()
    prompt = " ".join(a.prompt)
    be = BACKENDS[a.backend]
    if a.show_command:
        print(" ".join(json.dumps(c) if (" " in c or not c) else c for c in be.command(prompt, a.resume, a.model)))
        return

    live = be.new_state()

    def show(name, ev):
        n = len(live["tool_calls"])
        be.handle(ev, live)
        for c in live["tool_calls"][n:]:
            print(f"  -> {c['tool']}({json.dumps(c['input'])[:200]})", file=sys.stderr)

    r = ask(prompt, a.resume, a.model, on_event=show, backend=a.backend)
    if r["error"]:
        print(f"[agent error] {r['error']}", file=sys.stderr)
    print(r["answer"])
    print(f"\n[{r['backend']} | session {r['session_id']} | tools {len(r['tool_calls'])} | "
          f"receipts {', '.join(r['receipts_cited'])} | cost {r['cost_usd']}]", file=sys.stderr)


if __name__ == "__main__":
    main()
