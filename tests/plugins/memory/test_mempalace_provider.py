"""Tests for the MemPalace memory provider."""

from __future__ import annotations

import json
import time


def test_mempalace_provider_unavailable_by_default(monkeypatch):
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    monkeypatch.setattr(provider, "_load_provider_config", lambda: {"enabled": False})

    assert provider.is_available() is False


def test_mempalace_provider_available_when_enabled_and_tools_present(monkeypatch):
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    monkeypatch.setattr(provider, "_load_provider_config", lambda: {
        "enabled": True,
        "save_tool": "mcp_mempalace_save",
        "recover_tool": "mcp_mempalace_recover",
    })
    monkeypatch.setattr(provider, "_resolve_tool_handler", lambda name: (lambda args, **kw: "{}"))

    assert provider.is_available() is True


def test_redacts_api_keys_wallet_material_and_bearer_tokens():
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    text = "Bearer abc.def OPENAI_API_KEY=sk-test private_key=0x" + "a" * 64
    redacted = provider._redact(text)

    assert "sk-test" not in redacted
    assert "abc.def" not in redacted
    assert "0x" + "a" * 64 not in redacted
    assert "[REDACTED" in redacted or "***" in redacted


def test_redacts_private_key_blocks_and_sensitive_urls():
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    text = (
        "-----BEGIN " + "PRIVATE KEY-----\n"
        "abc123\n"
        "-----END " + "PRIVATE KEY-----\n"
        "https://example.test/callback?code=oauth-secret&state=ok&signature=sig-secret\n"
    )
    redacted = provider._redact(text)

    assert "abc123" not in redacted
    assert "oauth-secret" not in redacted
    assert "sig-secret" not in redacted
    assert "state=ok" in redacted


def test_build_compaction_packet_is_bounded_structured_and_not_raw_transcript():
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    provider._max_packet_chars = 1200
    user_raw = "Goal: fix compression bug in run_agent.py. PRIVATE USER TRANSCRIPT SENTENCE"
    assistant_raw = "Changed plan: add tests first. PRIVATE ASSISTANT TRANSCRIPT SENTENCE"
    tool_raw = "huge output PRIVATE TOOL LOG SENTENCE " * 1000
    messages = [
        {"role": "user", "content": user_raw},
        {"role": "assistant", "content": assistant_raw},
        {"role": "tool", "content": tool_raw},
    ]

    packet = provider._build_compaction_packet(messages, session_id="sid", model="m")

    assert "session_id: sid" in packet
    assert "Current task / goal candidates:" in packet
    assert "Files and artifacts mentioned:" in packet
    assert "run_agent.py" in packet
    assert len(packet) <= 1200
    assert "PRIVATE USER TRANSCRIPT SENTENCE" not in packet
    assert "PRIVATE ASSISTANT TRANSCRIPT SENTENCE" not in packet
    assert "PRIVATE TOOL LOG SENTENCE" not in packet
    assert "[USER]" not in packet
    assert "[ASSISTANT]" not in packet
    assert "[TOOL]" not in packet


def test_on_pre_compress_saves_structured_packet_and_indexes_short_id(tmp_path, monkeypatch):
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    provider._active = True
    provider._index_path = tmp_path / "mempalace_compaction_index.jsonl"
    provider._save_tool_name = "mcp_mempalace_save"
    provider._recover_tool_name = "mcp_mempalace_recover"

    calls = []

    def fake_save(args, **kwargs):
        calls.append(args)
        return json.dumps({"result": {"short_id": "abc1234"}})

    monkeypatch.setattr(provider, "_resolve_tool_handler", lambda name: fake_save)

    result = provider.on_pre_compress(
        [{"role": "user", "content": "Goal: important project state. RAW PRIVATE DETAIL"}],
        session_id="old-session",
        model="gpt-test",
        reason="compression",
    )

    assert calls
    assert calls[0]["session_name"].startswith("Hermes compaction old-session")
    assert "Current task / goal candidates:" in calls[0]["conversation_context"]
    assert "RAW PRIVATE DETAIL" not in calls[0]["conversation_context"]
    assert "abc1234" in result
    assert "abc1234" in provider._index_path.read_text()


def test_on_post_compress_reviews_recovered_packet_without_raw_dump(tmp_path, monkeypatch):
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    provider._active = True
    provider._index_path = tmp_path / "mempalace_compaction_index.jsonl"
    provider._index_path.write_text(json.dumps({
        "created_at": "2026-01-01T00:00:00Z",
        "session_id": "old-session",
        "short_id": "abc1234",
    }) + "\n")
    provider._last_compaction_short_id_by_session["old-session"] = "abc1234"
    provider._recover_tool_name = "mcp_mempalace_recover"
    provider._max_recovered_chars = 500
    provider._max_injected_chars = 1200

    recovered_packet = """
MemPalace Hermes pre-compaction continuity packet
Current task / goal candidates:
- Goal: fix compression bug in run_agent.py
Decisions and constraints:
- Do not save raw transcripts
Files and artifacts mentioned:
- run_agent.py
Commands/tests/verification mentioned:
- pytest tests/plugins/memory/test_mempalace_provider.py -q
Open blockers / unclear items:
- none detected
Next steps / remaining work:
- Run broader quality gates
PRIVATE RAW RECOVERED DUMP SENTENCE
"""

    def fake_recover(args, **kwargs):
        assert args["short_id"] == "abc1234"
        return json.dumps({"result": recovered_packet})

    monkeypatch.setattr(provider, "_resolve_tool_handler", lambda name: fake_recover)

    result = provider.on_post_compress(
        [{"role": "user", "content": "summary"}],
        session_id="new-session",
        parent_session_id="old-session",
    )

    assert "abc1234" in result
    assert "Goal: fix compression bug" in result
    assert "Do not save raw transcripts" in result
    assert "PRIVATE RAW RECOVERED DUMP SENTENCE" not in result
    assert "never assume" in result.lower()


def test_on_post_compress_uses_parent_session_not_global_last_short_id(tmp_path, monkeypatch):
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    provider._active = True
    provider._index_path = tmp_path / "mempalace_compaction_index.jsonl"
    provider._last_compaction_short_id_by_session["other-session"] = "wrong01"
    provider._last_compaction_short_id_by_session["old-session"] = "right01"
    provider._recover_tool_name = "mcp_mempalace_recover"

    def fake_recover(args, **kwargs):
        assert args["short_id"] == "right01"
        return json.dumps({"result": "Current task / goal candidates:\n- Goal: scoped session"})

    monkeypatch.setattr(provider, "_resolve_tool_handler", lambda name: fake_recover)

    result = provider.on_post_compress([], session_id="new-session", parent_session_id="old-session")

    assert "right01" in result


def test_call_tool_timeout_is_bounded(monkeypatch):
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    provider._tool_timeout_seconds = 0.01

    def slow(_args):
        time.sleep(1)
        return "{}"

    monkeypatch.setattr(provider, "_resolve_tool_handler", lambda name: slow)

    started = time.monotonic()
    try:
        provider._call_tool("mcp_mempalace_save", {})
    except TimeoutError:
        pass
    else:
        raise AssertionError("expected timeout")
    assert time.monotonic() - started < 0.5


def test_system_prompt_block_mentions_compaction_recovery_policy():
    from plugins.memory.mempalace import MemPalaceMemoryProvider

    provider = MemPalaceMemoryProvider()
    provider._active = True

    block = provider.system_prompt_block()

    assert "MemPalace" in block
    assert "compaction" in block.lower()
    assert "never assume" in block.lower()
    assert "secrets" in block.lower()
