import json
import subprocess

from model_tools import get_tool_definitions
from tools.registry import invalidate_check_fn_cache
from tools import archon_tool


def test_archon_tool_is_available_in_interactive_context(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    invalidate_check_fn_cache()
    tools = get_tool_definitions(enabled_toolsets=["archon"], quiet_mode=True)
    names = {tool["function"]["name"] for tool in tools}
    assert "archon" in names


def test_status_does_not_require_installed_archon(monkeypatch, tmp_path):
    monkeypatch.setattr(archon_tool.shutil, "which", lambda name: None)
    monkeypatch.setattr(archon_tool, "get_hermes_home", lambda: tmp_path)
    payload = json.loads(archon_tool.archon("status"))
    assert payload["success"] is True
    assert payload["installed"] is False
    assert payload["archon_home"] == str(tmp_path / "archon")


def test_workflow_run_requires_explicit_cwd(monkeypatch):
    monkeypatch.setattr(archon_tool, "_archon_binary", lambda: "/usr/local/bin/archon")
    payload = json.loads(
        archon_tool.archon(
            "workflow_run",
            workflow="archon-idea-to-pr",
            prompt="Add tests",
        )
    )
    assert payload["success"] is False
    assert "cwd is required" in payload["error"]


def test_workflow_list_invokes_archon_without_shell(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(archon_tool, "_archon_binary", lambda: "/usr/local/bin/archon")
    monkeypatch.setattr(archon_tool, "_archon_home", lambda: tmp_path / "archon")

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout='[{"name":"archon-assist"}]', stderr="")

    monkeypatch.setattr(archon_tool.subprocess, "run", fake_run)
    payload = json.loads(archon_tool.archon("workflow_list", cwd=str(tmp_path)))
    assert payload["success"] is True
    assert calls["cmd"] == ["/usr/local/bin/archon", "workflow", "list", "--json"]
    assert calls["kwargs"]["cwd"] == str(tmp_path)


def test_archon_output_is_redacted(monkeypatch, tmp_path):
    monkeypatch.setattr(archon_tool, "_archon_binary", lambda: "/usr/local/bin/archon")
    monkeypatch.setattr(archon_tool, "_archon_home", lambda: tmp_path / "archon")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="token=secret-value\nAuthorization: Bearer abc123\n",
            stderr="",
        )

    monkeypatch.setattr(archon_tool.subprocess, "run", fake_run)
    payload = json.loads(archon_tool.archon("workflow_list", cwd=str(tmp_path)))
    assert "secret-value" not in payload["stdout"]
    assert "abc123" not in payload["stdout"]
