import json
from pathlib import Path

from scripts.pai_activation_status import build_report, main


def _write_pai_home(root: Path, *, include_pai_skill: bool = True) -> None:
    (root / "cron").mkdir(parents=True)
    (root / "skills" / "autonomous-ai-agents" / "pai-engineer-agent").mkdir(parents=True)
    (root / "archon").mkdir()
    (root / "config.yaml").write_text(
        """
agent:
  system_prompt: "PAI v5.0.0 operating frame is active"
  prefill_messages_file: pai-v5-prefill.json
prefill_messages_file: pai-v5-prefill.json
archon:
  binary: /usr/local/bin/archon
delegation:
  default_toolsets:
    - terminal
    - file
""",
        encoding="utf-8",
    )
    (root / "pai-v5-prefill.json").write_text(
        json.dumps([
            {
                "role": "user",
                "content": "PAI v5.0.0 OBSERVE -> THINK -> PLAN -> BUILD -> EXECUTE -> VERIFY -> LEARN",
            }
        ]),
        encoding="utf-8",
    )
    (root / "pai-v5-model-schema.md").write_text("# PAI v5.0.0 Model Schema\n", encoding="utf-8")
    (root / "skills" / "autonomous-ai-agents" / "pai-engineer-agent" / "SKILL.md").write_text(
        "# PAI v5.0.0 Engineer\n",
        encoding="utf-8",
    )
    skills = ["autonomous-ai-agents/pai-engineer-agent"] if include_pai_skill else []
    (root / "cron" / "jobs.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {"id": "abc123abc123", "name": "model-job", "enabled": True, "skills": skills},
                    {
                        "id": "def456def456",
                        "name": "script-job",
                        "enabled": True,
                        "script": "watch.py",
                        "no_agent": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )


def test_build_report_passes_when_pai_surfaces_are_present(tmp_path):
    _write_pai_home(tmp_path)
    report = build_report(tmp_path)
    assert report["ideal_state_pass"] is True
    assert report["cron"]["model_jobs_missing_pai_skill"] == []
    assert len(report["cron"]["script_no_agent_exemptions"]) == 1


def test_build_report_flags_model_cron_missing_pai_skill(tmp_path):
    _write_pai_home(tmp_path, include_pai_skill=False)
    report = build_report(tmp_path)
    assert report["ideal_state_pass"] is False
    assert report["checks"]["cron_model_jobs_have_pai"] is False
    assert report["cron"]["model_jobs_missing_pai_skill"][0]["name"] == "model-job"


def test_main_writes_json_and_markdown_artifacts(tmp_path, capsys):
    _write_pai_home(tmp_path)
    json_out = tmp_path / "status.json"
    md_out = tmp_path / "status.md"
    assert main(["--hermes-home", str(tmp_path), "--json-out", str(json_out), "--md-out", str(md_out)]) == 0
    assert json.loads(json_out.read_text(encoding="utf-8"))["ideal_state_pass"] is True
    assert "Hermes PAI v5.0.0 Activation Status" in md_out.read_text(encoding="utf-8")
    assert '"ideal_state_pass": true' in capsys.readouterr().out.lower()
