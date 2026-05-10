"""Archon workflow automation tool for Hermes.

The tool wraps the Archon CLI with argv-based subprocess calls, redacted
output, and explicit target directories. It is safe to expose in normal Hermes
toolsets because it does not run shell pipelines or installers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from hermes_cli.config import get_hermes_home, load_config
from tools.registry import registry, tool_error


_SECRET_PATTERNS = [
    re.compile(r"\b(sk_live_|sk_test_|pk_live_|pk_test_|whsec_)[A-Za-z0-9_]+\b"),
    re.compile(r"([?&](?:api[_-]?key|apikey|key|token|secret|password|auth)=)[^&\s\"'`]+", re.I),
    re.compile(r"\b(api[_-]?key|token|password|secret|mnemonic|private[_-]?key)(\s*[=:]\s*)([\"'])?[^\s\"'`,}]+\3?", re.I),
    re.compile(r"(Authorization:\s*Bearer\s+)[^\s\"'`]+", re.I),
]


def _redact(text: str) -> str:
    redacted = text or ""
    for pattern in _SECRET_PATTERNS:
        if pattern.pattern.startswith(r"\b(sk_"):
            redacted = pattern.sub("[REDACTED_SECRET]", redacted)
        elif pattern.pattern.startswith("([?&]"):
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        elif pattern.pattern.startswith(r"\b(api"):
            redacted = pattern.sub(r"\1\2[REDACTED]", redacted)
        else:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
    return redacted


def _tail(text: str, max_chars: int = 24_000) -> str:
    text = _redact(text or "")
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _archon_config() -> dict[str, Any]:
    cfg = load_config()
    archon_cfg = cfg.get("archon", {})
    return archon_cfg if isinstance(archon_cfg, dict) else {}


def _archon_home() -> Path:
    cfg = _archon_config()
    raw = os.getenv("ARCHON_HOME") or cfg.get("home")
    if raw:
        return Path(str(raw)).expanduser().resolve()
    return (get_hermes_home() / "archon").resolve()


def _archon_binary() -> str | None:
    cfg = _archon_config()
    configured = (
        os.getenv("HERMES_ARCHON_BIN")
        or os.getenv("ARCHON_BIN")
        or cfg.get("binary")
    )
    if configured:
        path = Path(str(configured)).expanduser()
        if path.exists():
            return str(path)
        if os.sep not in str(configured):
            return shutil.which(str(configured))
        return None
    return shutil.which("archon")


def _safe_bool_env(name: str) -> bool:
    return bool(os.getenv(name))


def _status() -> dict[str, Any]:
    binary = _archon_binary()
    home = _archon_home()
    cfg_path = home / "config.yaml"
    return {
        "success": True,
        "installed": bool(binary),
        "binary": binary,
        "archon_home": str(home),
        "config_path": str(cfg_path),
        "config_exists": cfg_path.exists(),
        "telemetry_disabled": os.getenv("ARCHON_TELEMETRY_DISABLED", "1") != "0"
        or os.getenv("DO_NOT_TRACK") == "1",
        "dependencies": {
            "bun": bool(shutil.which("bun")),
            "gh": bool(shutil.which("gh")),
            "claude": bool(shutil.which("claude") or os.getenv("CLAUDE_BIN_PATH")),
            "codex": bool(shutil.which("codex") or os.getenv("CODEX_BIN_PATH")),
        },
        "auth_presence": {
            "codex_auth_json": (Path.home() / ".codex" / "auth.json").exists(),
            "codex_env": all(_safe_bool_env(name) for name in (
                "CODEX_ID_TOKEN",
                "CODEX_ACCESS_TOKEN",
                "CODEX_REFRESH_TOKEN",
                "CODEX_ACCOUNT_ID",
            )),
            "claude_global_or_env": bool(
                os.getenv("CLAUDE_USE_GLOBAL_AUTH")
                or os.getenv("CLAUDE_CODE_OAUTH_TOKEN")
                or os.getenv("CLAUDE_API_KEY")
            ),
        },
    }


def _install_plan() -> dict[str, Any]:
    home = _archon_home()
    return {
        "success": True,
        "installed": bool(_archon_binary()),
        "archon_home": str(home),
        "recommended": [
            "Install Archon CLI with the official installer or Homebrew.",
            "Set ARCHON_HOME to Hermes' managed Archon directory for isolated runtime state.",
            "Use existing Codex or Claude auth; do not paste tokens into chat.",
            "Run `hermes archon doctor` and `hermes archon workflows --cwd /path/to/repo` before workflow runs.",
        ],
        "commands": [
            "curl -fsSL https://archon.diy/install | bash",
            f"mkdir -p {home}",
            f"ARCHON_HOME={home} archon version",
            f"ARCHON_HOME={home} archon workflow list --cwd /path/to/repo --json",
        ],
    }


def _resolve_cwd(cwd: str | None) -> Path:
    path = Path(cwd).expanduser() if cwd else Path.cwd()
    resolved = path.resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"cwd does not exist or is not a directory: {cwd!r}")
    return resolved


def _run_archon(argv: list[str], cwd: Path | None, timeout: int) -> dict[str, Any]:
    binary = _archon_binary()
    if not binary:
        return {
            "success": False,
            "error": "Archon CLI is not installed or not configured. Use action=status or action=install_plan.",
            "status": _status(),
        }

    env = os.environ.copy()
    env["ARCHON_HOME"] = str(_archon_home())
    env.setdefault("ARCHON_TELEMETRY_DISABLED", "1")
    env.setdefault("DO_NOT_TRACK", "1")

    cmd = [binary, *argv]
    try:
        cp = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=max(1, min(int(timeout or 600), 7200)),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "success": False,
            "timeout": True,
            "command": cmd,
            "cwd": str(cwd) if cwd else None,
            "stdout": _tail(exc.stdout or ""),
            "stderr": _tail(exc.stderr or ""),
            "error": f"Archon command timed out after {timeout} seconds.",
        }

    return {
        "success": cp.returncode == 0,
        "returncode": cp.returncode,
        "command": cmd,
        "cwd": str(cwd) if cwd else None,
        "stdout": _tail(cp.stdout),
        "stderr": _tail(cp.stderr),
    }


def _doctor_probe(cwd: Path | None, timeout: int) -> dict[str, Any]:
    status = _status()
    version = _run_archon(["version"], None, timeout)
    workflow_list = None
    if cwd is not None:
        workflow_list = _run_archon(["workflow", "list", "--json"], cwd, timeout)
    checks = {
        "installed": bool(status.get("installed")),
        "config_exists": bool(status.get("config_exists")),
        "version_command": bool(version.get("success")),
        "workflow_list": None if workflow_list is None else bool(workflow_list.get("success")),
    }
    return {
        "success": all(value is not False for value in checks.values()),
        "checks": checks,
        "status": status,
        "version": version,
        "workflow_list": workflow_list,
        "note": "Hermes doctor uses version plus workflow-list probes for Archon builds without a native doctor command.",
    }


def archon(
    action: str,
    cwd: str | None = None,
    workflow: str | None = None,
    prompt: str | None = None,
    branch: str | None = None,
    no_worktree: bool = False,
    json_output: bool = True,
    target: str | None = None,
    run_id: str | None = None,
    days: int | None = None,
    timeout: int = 600,
) -> str:
    """Execute a policy-aware Archon integration action."""
    normalized = (action or "").strip().lower().replace("-", "_")
    try:
        if normalized == "status":
            return json.dumps(_status(), indent=2)
        if normalized == "install_plan":
            return json.dumps(_install_plan(), indent=2)

        resolved_cwd = _resolve_cwd(cwd) if cwd else None

        if normalized == "doctor":
            return json.dumps(_doctor_probe(resolved_cwd, timeout), indent=2)
        if normalized == "workflow_list":
            argv = ["workflow", "list"]
            if json_output:
                argv.append("--json")
            return json.dumps(_run_archon(argv, resolved_cwd, timeout), indent=2)
        if normalized == "workflow_status":
            argv = ["workflow", "status"]
            if json_output:
                argv.append("--json")
            return json.dumps(_run_archon(argv, resolved_cwd, timeout), indent=2)
        if normalized == "workflow_run":
            if not workflow:
                return tool_error("workflow is required for workflow_run", success=False)
            if not prompt:
                return tool_error("prompt is required for workflow_run", success=False)
            if not resolved_cwd:
                return tool_error("cwd is required for workflow_run so Archon targets the intended repository", success=False)
            argv = ["workflow", "run", workflow, prompt, "--cwd", str(resolved_cwd)]
            if branch:
                argv.extend(["--branch", branch])
            if no_worktree:
                argv.append("--no-worktree")
            return json.dumps(_run_archon(argv, resolved_cwd, timeout), indent=2)
        if normalized == "workflow_resume":
            if not run_id:
                return tool_error("run_id is required for workflow_resume", success=False)
            return json.dumps(_run_archon(["workflow", "resume", run_id], resolved_cwd, timeout), indent=2)
        if normalized == "workflow_abandon":
            if not run_id:
                return tool_error("run_id is required for workflow_abandon", success=False)
            return json.dumps(_run_archon(["workflow", "abandon", run_id], resolved_cwd, timeout), indent=2)
        if normalized == "workflow_cleanup":
            argv = ["workflow", "cleanup"]
            if days is not None:
                argv.append(str(days))
            return json.dumps(_run_archon(argv, resolved_cwd, timeout), indent=2)
        if normalized == "validate":
            kind = target or "workflows"
            if kind not in {"workflows", "commands"}:
                return tool_error("target must be 'workflows' or 'commands' for validate", success=False)
            argv = ["validate", kind]
            if json_output:
                argv.append("--json")
            return json.dumps(_run_archon(argv, resolved_cwd, timeout), indent=2)
        if normalized == "skill_install":
            if not resolved_cwd:
                return tool_error("cwd is required for skill_install", success=False)
            return json.dumps(_run_archon(["skill", "install", str(resolved_cwd)], resolved_cwd, timeout), indent=2)

        return tool_error(f"Unknown Archon action: {action}", success=False)
    except Exception as exc:
        return tool_error(f"archon: {type(exc).__name__}: {exc}", success=False)


ARCHON_SCHEMA = {
    "name": "archon",
    "description": "Run and inspect Archon deterministic AI coding workflows from Hermes.",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "One of: status, install_plan, doctor, workflow_list, workflow_status, workflow_run, workflow_resume, workflow_abandon, workflow_cleanup, validate, skill_install",
            },
            "cwd": {"type": "string", "description": "Target repository path. Required for workflow_run and skill_install."},
            "workflow": {"type": "string", "description": "Archon workflow name for workflow_run."},
            "prompt": {"type": "string", "description": "Workflow task prompt for workflow_run."},
            "branch": {"type": "string", "description": "Optional branch name for Archon's worktree."},
            "no_worktree": {"type": "boolean", "default": False},
            "json_output": {"type": "boolean", "default": True},
            "target": {"type": "string", "description": "For validate: workflows or commands."},
            "run_id": {"type": "string", "description": "Workflow run id for resume/abandon."},
            "days": {"type": "integer", "description": "Retention days for workflow_cleanup."},
            "timeout": {"type": "integer", "default": 600},
        },
        "required": ["action"],
    },
}


def check_archon_requirements() -> bool:
    return bool(
        os.getenv("HERMES_INTERACTIVE")
        or os.getenv("HERMES_GATEWAY_SESSION")
        or os.getenv("HERMES_EXEC_ASK")
    )


registry.register(
    name="archon",
    toolset="archon",
    schema=ARCHON_SCHEMA,
    handler=lambda args, **kw: archon(
        action=args.get("action", ""),
        cwd=args.get("cwd"),
        workflow=args.get("workflow"),
        prompt=args.get("prompt"),
        branch=args.get("branch"),
        no_worktree=bool(args.get("no_worktree", False)),
        json_output=bool(args.get("json_output", True)),
        target=args.get("target"),
        run_id=args.get("run_id"),
        days=args.get("days"),
        timeout=args.get("timeout", 600),
    ),
    check_fn=check_archon_requirements,
    emoji="A",
    max_result_size_chars=30_000,
)
