"""Regression tests for memory-provider continuity around context compression."""

from unittest.mock import MagicMock

from run_agent import AIAgent


def _bare_agent():
    agent = AIAgent.__new__(AIAgent)
    agent.session_id = "old-session"
    agent.model = "test-model"
    agent.platform = "cli"
    agent.log_prefix = ""
    agent._memory_manager = MagicMock()
    agent._session_db = None
    agent._todo_store = MagicMock()
    agent._todo_store.format_for_injection.return_value = ""
    agent._invalidate_system_prompt = MagicMock()
    agent._build_system_prompt = MagicMock(return_value="system")
    agent._cached_system_prompt = "system"
    agent._emit_warning = MagicMock()
    agent._vprint = MagicMock()
    agent.tools = []
    agent.context_compressor = MagicMock()
    agent.context_compressor.compress.return_value = [
        {"role": "user", "content": "[Compacted summary]"}
    ]
    agent.context_compressor.compression_count = 1
    agent.context_compressor.last_prompt_tokens = 0
    agent.context_compressor.last_completion_tokens = 0
    return agent


def test_compress_context_calls_memory_before_and_after_compression(monkeypatch):
    """Compression should archive detail first, then recover a pointer/excerpt."""
    monkeypatch.setattr("run_agent.estimate_request_tokens_rough", lambda *a, **k: 123)
    agent = _bare_agent()
    agent._memory_manager.on_pre_compress.return_value = "PRE-COMPRESSION DETAIL PACKET"
    agent._memory_manager.on_post_compress.return_value = "RECOVERED MEMPALACE DETAIL"

    messages = [{"role": "user", "content": "critical uncompressed detail"}]
    compressed, system = agent._compress_context(
        messages,
        "system",
        approx_tokens=999,
        focus_topic="debug",
    )

    agent._memory_manager.on_pre_compress.assert_called_once()
    agent.context_compressor.compress.assert_called_once()
    agent._memory_manager.on_post_compress.assert_called_once()
    assert any("RECOVERED MEMPALACE DETAIL" in m.get("content", "") for m in compressed)
    recall = next(m.get("content", "") for m in compressed if "RECOVERED MEMPALACE DETAIL" in m.get("content", ""))
    assert "<memory-context>" in recall
    assert "NOT new user input" in recall
    assert system == "system"


def test_pre_compress_detail_is_given_to_compressor_without_mutating_history(monkeypatch):
    """Provider context should improve the summary prompt without persisting as raw history."""
    monkeypatch.setattr("run_agent.estimate_request_tokens_rough", lambda *a, **k: 123)
    agent = _bare_agent()
    agent._memory_manager.on_pre_compress.return_value = "PRE-COMPRESSION DETAIL PACKET"
    agent._memory_manager.on_post_compress.return_value = ""

    messages = [{"role": "user", "content": "critical uncompressed detail"}]
    compressed, _ = agent._compress_context(messages, "system", approx_tokens=999)

    compress_messages = agent.context_compressor.compress.call_args.args[0]
    assert any("PRE-COMPRESSION DETAIL PACKET" in m.get("content", "") for m in compress_messages)
    assert all("PRE-COMPRESSION DETAIL PACKET" not in m.get("content", "") for m in messages)
    assert all("PRE-COMPRESSION DETAIL PACKET" not in m.get("content", "") for m in compressed)
