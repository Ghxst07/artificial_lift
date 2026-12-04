"""Agent backends: command lines and stream parsing for Claude Code, Gemini CLI and Antigravity CLI.
Uses stand-in CLIs (tests/fake_cli) that emit each tool's documented stream-json events."""
import json
from pathlib import Path

import pytest

from alspine import agent

FAKE = Path(__file__).parent / "fake_cli"


def test_commands_restrict_to_alspine():
    c = agent.BACKENDS["claude"].command("q", model="haiku")
    assert c[c.index("--allowedTools") + 1] == "mcp__alspine" and c[c.index("--tools") + 1] == ""
    g = agent.BACKENDS["gemini"].command("q", resume="sid", model="gemini-3.5-flash")
    assert g[g.index("--allowed-mcp-server-names") + 1] == "alspine" and g[g.index("--resume") + 1] == "sid"
    assert "operating_rules" not in g[g.index("-p") + 1]          # rules only on the first turn
    assert "operating_rules" in agent.BACKENDS["gemini"].command("q")[2]
    y = agent.BACKENDS["antigravity"].command("q", resume="c1")
    assert "--sandbox" in y and y[y.index("--conversation") + 1] == "c1"


def test_project_mcp_configs_point_to_server():
    root = agent.ROOT
    g = json.loads((root / ".gemini" / "settings.json").read_text())
    assert g["mcpServers"]["alspine"]["args"] == ["-m", "alspine.mcp_server"] and g["tools"]["core"] == []
    y = json.loads((root / ".agents" / "mcp_config.json").read_text())
    assert y["mcpServers"]["alspine"]["args"] == ["-m", "alspine.mcp_server"]


@pytest.mark.parametrize("name,expected", [("mcp__alspine__diagnose", "diagnose"), ("mcp_alspine_fleet_risk", "fleet_risk"),
                                           ("alspine/get_well", "get_well"), ("lift_need", "lift_need")])
def test_tool_name(name, expected):
    assert agent.tool_name(name) == expected


def test_gemini_stream(monkeypatch):
    monkeypatch.setenv("GEMINI_BIN", str(FAKE / "gemini"))
    r = agent.ask("what is wrong with W04?", backend="gemini")
    assert r["error"] is None and r["backend"] == "gemini"
    assert r["answer"] == "W04 has tripped (receipt R-abc123)."
    assert r["tool_calls"] == [{"tool": "diagnose", "input": {"well": "W04"}}]
    assert r["session_id"].startswith("3f0c9a52") and r["receipts_cited"] == ["R-abc123"]


@pytest.mark.parametrize("tty_only", ["0", "1"])
def test_antigravity_stream_and_pty_fallback(monkeypatch, tty_only):
    monkeypatch.setenv("AGY_BIN", str(FAKE / "agy"))
    monkeypatch.setenv("FAKE_AGY_TTY_ONLY", tty_only)
    r = agent.ask("fleet?", backend="antigravity", resume="conv-7")
    assert r["error"] is None, r
    assert r["tool_calls"] == [{"tool": "fleet_risk", "input": {}}]          # de-duplicated step updates
    assert r["session_id"] == "conv-7" and r["receipts_cited"] == ["R-def456"]


def test_missing_cli_is_reported(monkeypatch):
    monkeypatch.setenv("AGY_BIN", "/nonexistent/agy")
    r = agent.ask("x", backend="antigravity")
    assert "not found" in r["error"] and "AGY_BIN" in r["error"]
