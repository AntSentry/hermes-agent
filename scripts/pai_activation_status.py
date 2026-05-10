#!/usr/bin/env python3
"""Emit a deterministic Hermes PAI v5.0.0 activation status report.

This probe is intentionally script-only. It does not call a model, read secret
values, mutate cron jobs, or perform wallet/public actions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
from typing import Any

import yaml


PAI_SKILL = "autonomous-ai-agents/pai-engineer-agent"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _skill_list(job: dict[str, Any]) -> list[str]:
    skills = job.get("skills")
    if skills is None:
        legacy = job.get("skill")
        return [str(legacy)] if legacy else []
    if isinstance(skills, str):
        return [skills]
    if isinstance(skills, list):
        return [str(item) for item in skills if str(item)]
    return []


def _cron_report(hermes_home: Path) -> dict[str, Any]:
    jobs_path = hermes_home / "cron" / "jobs.json"
    payload = _read_json(jobs_path) or {}
    jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
    if not isinstance(jobs, list):
        jobs = []

    enabled = [job for job in jobs if isinstance(job, dict) and job.get("enabled", True)]
    model_jobs = [job for job in enabled if not job.get("no_agent") and not job.get("script")]
    script_jobs = [job for job in enabled if job.get("no_agent") or job.get("script")]
    missing_pai = [
        {
            "id": job.get("id"),
            "name": job.get("name"),
            "skills": _skill_list(job),
        }
        for job in model_jobs
        if PAI_SKILL not in _skill_list(job)
    ]
    error_jobs = [
        {
            "id": job.get("id"),
            "name": job.get("name"),
            "last_status": str(job.get("last_status") or ""),
            "last_error": str(job.get("last_error") or ""),
        }
        for job in enabled
        if str(job.get("last_status") or "").startswith("error")
    ]

    return {
        "jobs_path": str(jobs_path),
        "enabled_count": len(enabled),
        "model_job_count": len(model_jobs),
        "script_job_count": len(script_jobs),
        "model_jobs_missing_pai_skill": missing_pai,
        "script_no_agent_exemptions": [
            {
                "id": job.get("id"),
                "name": job.get("name"),
                "script": job.get("script"),
                "skills": _skill_list(job),
                "last_status": str(job.get("last_status") or ""),
            }
            for job in script_jobs
        ],
        "active_error_jobs": error_jobs,
    }


def build_report(hermes_home: Path) -> dict[str, Any]:
    hermes_home = hermes_home.expanduser().resolve()
    cfg_path = hermes_home / "config.yaml"
    cfg = _read_yaml(cfg_path)
    agent_cfg = cfg.get("agent", {}) if isinstance(cfg.get("agent"), dict) else {}
    prefill_name = agent_cfg.get("prefill_messages_file") or cfg.get("prefill_messages_file")
    prefill_path = hermes_home / str(prefill_name) if prefill_name else hermes_home / "pai-v5-prefill.json"
    prefill = _read_json(prefill_path)
    prefill_text = json.dumps(prefill or "")
    schema_path = hermes_home / "pai-v5-model-schema.md"
    schema_text = schema_path.read_text(encoding="utf-8") if schema_path.exists() else ""
    skill_path = hermes_home / "skills" / "autonomous-ai-agents" / "pai-engineer-agent" / "SKILL.md"
    skill_text = skill_path.read_text(encoding="utf-8") if skill_path.exists() else ""

    cron = _cron_report(hermes_home)
    checks = {
        "config_exists": cfg_path.exists(),
        "schema_exists": schema_path.exists() and "PAI v5.0.0" in schema_text,
        "skill_exists": skill_path.exists() and "PAI v5.0.0" in skill_text,
        "agent_instruction_mentions_pai": "PAI v5.0.0" in str(agent_cfg.get("system_prompt", "")),
        "agent_prefill_file_set": agent_cfg.get("prefill_messages_file") == "pai-v5-prefill.json",
        "root_prefill_file_set": cfg.get("prefill_messages_file") == "pai-v5-prefill.json",
        "prefill_mentions_pai": "PAI v5.0.0" in prefill_text,
        "prefill_mentions_algorithm": "OBSERVE -> THINK -> PLAN -> BUILD -> EXECUTE -> VERIFY -> LEARN" in prefill_text,
        "cron_model_jobs_have_pai": not cron["model_jobs_missing_pai_skill"],
        "script_jobs_are_reported_as_exemptions": bool(cron["script_no_agent_exemptions"]) or cron["script_job_count"] == 0,
        "archon_configured": bool((cfg.get("archon") or {}).get("binary")) if isinstance(cfg.get("archon"), dict) else False,
        "delegation_toolsets_configured": "delegation" in cfg and bool((cfg.get("delegation") or {}).get("default_toolsets")),
    }
    ideal_state_pass = all(checks.values())

    return {
        "generated_at": _now_iso(),
        "hermes_home": str(hermes_home),
        "pai_skill": PAI_SKILL,
        "checks": checks,
        "ideal_state_pass": ideal_state_pass,
        "cron": cron,
        "limits": [
            "PAI is enforced through Hermes-controlled prompts, skills, config, cron metadata, artifacts, and verification loops.",
            "Third-party model internals are not modified.",
            "No-agent script jobs are deterministic exemptions and must be consumed by PAI-governed agents or supervisors.",
        ],
        "anti_criteria": [
            "No secrets, API keys, wallet material, raw logs, raw transcripts, or payment URLs are included.",
            "No wallet signing, buys, approvals, leverage, bridges, or public submissions are performed by this probe.",
        ],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    checks = report["checks"]
    lines = [
        "# Hermes PAI v5.0.0 Activation Status",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- hermes_home: `{report['hermes_home']}`",
        f"- ideal_state_pass: `{report['ideal_state_pass']}`",
        "",
        "## Checks",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {key}: `{bool(value)}`")
    lines.extend([
        "",
        "## Cron",
        "",
        f"- enabled_count: `{report['cron']['enabled_count']}`",
        f"- model_job_count: `{report['cron']['model_job_count']}`",
        f"- script_job_count: `{report['cron']['script_job_count']}`",
        f"- model_jobs_missing_pai_skill: `{len(report['cron']['model_jobs_missing_pai_skill'])}`",
        f"- active_error_jobs: `{len(report['cron']['active_error_jobs'])}`",
        "",
        "No secrets, wallet material, raw logs, raw transcripts, or payment URLs are included.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-home", default=str(Path.home() / ".hermes"))
    parser.add_argument("--json-out", help="Optional JSON artifact path")
    parser.add_argument("--md-out", help="Optional Markdown artifact path")
    args = parser.parse_args(argv)

    report = build_report(Path(args.hermes_home))
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)

    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    if args.md_out:
        write_markdown(report, Path(args.md_out))

    return 0 if report["ideal_state_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
