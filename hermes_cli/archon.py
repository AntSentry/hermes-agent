"""Hermes CLI facade for Archon workflow automation."""
from __future__ import annotations

import json
import sys


def _emit(payload: str, *, json_mode: bool) -> int:
    if json_mode:
        print(payload)
        try:
            data = json.loads(payload)
            return 0 if data.get("success", data.get("installed", True)) is not False else 1
        except Exception:
            return 0

    try:
        data = json.loads(payload)
    except Exception:
        print(payload)
        return 0

    if "stdout" in data or "stderr" in data:
        stdout = data.get("stdout") or ""
        stderr = data.get("stderr") or ""
        if stdout:
            print(stdout, end="" if stdout.endswith("\n") else "\n")
        if stderr:
            print(stderr, file=sys.stderr, end="" if stderr.endswith("\n") else "\n")
        return 0 if data.get("success") else int(data.get("returncode") or 1)

    print(json.dumps(data, indent=2))
    return 0 if data.get("success", True) else 1


def archon_command(args) -> int:
    """Dispatch `hermes archon ...` commands through the Hermes Archon tool."""
    from tools.archon_tool import archon

    sub = getattr(args, "archon_command", None) or "status"
    json_mode = bool(getattr(args, "json", False))

    if sub == "status":
        return _emit(archon("status"), json_mode=True)
    if sub == "install-plan":
        return _emit(archon("install_plan"), json_mode=True)
    if sub == "doctor":
        return _emit(
            archon("doctor", cwd=getattr(args, "cwd", None), timeout=getattr(args, "timeout", 600)),
            json_mode=json_mode,
        )
    if sub == "workflows":
        return _emit(
            archon(
                "workflow_list",
                cwd=getattr(args, "cwd", None),
                json_output=not bool(getattr(args, "plain", False)),
                timeout=getattr(args, "timeout", 600),
            ),
            json_mode=True,
        )
    if sub == "run":
        return _emit(
            archon(
                "workflow_run",
                cwd=getattr(args, "cwd", None),
                workflow=getattr(args, "workflow", None),
                prompt=getattr(args, "prompt", None),
                branch=getattr(args, "branch", None),
                no_worktree=bool(getattr(args, "no_worktree", False)),
                timeout=getattr(args, "timeout", 1800),
            ),
            json_mode=json_mode,
        )
    if sub == "workflow-status":
        return _emit(
            archon(
                "workflow_status",
                cwd=getattr(args, "cwd", None),
                json_output=not bool(getattr(args, "plain", False)),
                timeout=getattr(args, "timeout", 600),
            ),
            json_mode=True,
        )
    if sub == "resume":
        return _emit(
            archon(
                "workflow_resume",
                cwd=getattr(args, "cwd", None),
                run_id=getattr(args, "run_id", None),
                timeout=getattr(args, "timeout", 1800),
            ),
            json_mode=json_mode,
        )
    if sub == "abandon":
        return _emit(
            archon(
                "workflow_abandon",
                cwd=getattr(args, "cwd", None),
                run_id=getattr(args, "run_id", None),
                timeout=getattr(args, "timeout", 600),
            ),
            json_mode=json_mode,
        )
    if sub == "cleanup":
        return _emit(
            archon(
                "workflow_cleanup",
                cwd=getattr(args, "cwd", None),
                days=getattr(args, "days", None),
                timeout=getattr(args, "timeout", 600),
            ),
            json_mode=json_mode,
        )
    if sub == "validate":
        return _emit(
            archon(
                "validate",
                cwd=getattr(args, "cwd", None),
                target=getattr(args, "target", None),
                json_output=not bool(getattr(args, "plain", False)),
                timeout=getattr(args, "timeout", 600),
            ),
            json_mode=True,
        )
    if sub == "skill-install":
        return _emit(
            archon(
                "skill_install",
                cwd=getattr(args, "cwd", None),
                timeout=getattr(args, "timeout", 600),
            ),
            json_mode=json_mode,
        )

    print(f"Unknown archon subcommand: {sub}", file=sys.stderr)
    return 1
