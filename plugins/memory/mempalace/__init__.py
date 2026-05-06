"""MemPalace memory provider for compression continuity.

This provider is intentionally narrow: it does not replace Hermes' built-in
memory. When explicitly enabled, it stores a redacted, bounded, structured
continuity packet before context compression and recovers/reviews that packet
after compression so the compacted session keeps a concise detail pointer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "save_tool": "mcp_mempalace_save",
    "recover_tool": "mcp_mempalace_recover",
    "tool_aliases": True,
    "tool_timeout_seconds": 8.0,
    "max_packet_chars": 18000,
    "max_recovered_chars": 8000,
    "max_injected_chars": 3000,
    "index_file": "mempalace_compaction_index.jsonl",
    "redact": True,
}

_SHORT_ID_RE = re.compile(r"\b[A-Za-z0-9_-]{7}\b")
_FILE_RE = re.compile(r"(?<![A-Za-z0-9_./~-])(?:[A-Za-z0-9_.~-]+/)+[A-Za-z0-9_.~-]+")
_COMMAND_RE = re.compile(r"(?:^|\n)\s*(?:Run:|Command:|\$)\s*([^\n]+)", re.IGNORECASE)
_GOAL_RE = re.compile(r"\b(?:goal|task|objective|implement|fix|build|execute|plan)\b", re.IGNORECASE)
_DECISION_RE = re.compile(r"\b(?:decision|decided|changed plan|constraint|must|should|never|do not|requirement|spec)\b", re.IGNORECASE)
_BLOCKER_RE = re.compile(r"\b(?:blocker|blocked|fail|failed|error|unclear|unknown|missing|cannot|could not)\b", re.IGNORECASE)
_NEXT_RE = re.compile(r"\b(?:next step|todo|follow[- ]?up|remaining|need to|should run|pending)\b", re.IGNORECASE)
_TEST_RE = re.compile(r"\b(?:pytest|passed|failed|skipped|lint|build|test|verify|verification|quality gate)\b", re.IGNORECASE)
_SECTION_RE = re.compile(r"^(Current task / goal candidates|Decisions and constraints|Files and artifacts mentioned|Commands/tests/verification mentioned|Open blockers / unclear items|Next steps / remaining work|Instruction for future model):\s*$", re.MULTILINE)

_SECRET_PATTERNS = [
    (re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE), "Bearer [REDACTED_BEARER_TOKEN]"),
    (re.compile(r"\b(?:sk|rk|pk|gk)-[A-Za-z0-9_-]{2,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|github_pat|xox[baprs])-[A-Za-z0-9_-]{6,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b0x[a-fA-F0-9]{64}\b"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\b[a-fA-F0-9]{64}\b"), "[REDACTED_HEX_SECRET]"),
    (re.compile(r"-----BEGIN[A-Z ]*PRIVATE KEY-----[\s\S]*?-----END[A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY_BLOCK]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|token|secret|password|private[_-]?key|seed|mnemonic)\s*[:=]\s*['\"]?[^\s'\"]+"),
        lambda m: f"{m.group(1)}=[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)([?&](?:api[_-]?key|key|token|secret|password|signature|access_token|code)=)[^&#\s]+"),
        lambda m: f"{m.group(1)}[REDACTED_SECRET]",
    ),
    (
        re.compile(r"\b(?:[a-z]+\s+){11,23}[a-z]+\b", re.IGNORECASE),
        "[REDACTED_POSSIBLE_SEED_PHRASE]",
    ),
]


class MemPalaceMemoryProvider(MemoryProvider):
    """Bridge Hermes compression lifecycle hooks to MemPalace MCP tools."""

    def __init__(self) -> None:
        self._active = False
        self._session_id = ""
        self._hermes_home = Path.home() / ".hermes"
        self._save_tool_name = str(_DEFAULTS["save_tool"])
        self._recover_tool_name = str(_DEFAULTS["recover_tool"])
        self._tool_aliases = bool(_DEFAULTS["tool_aliases"])
        self._tool_timeout_seconds = float(_DEFAULTS["tool_timeout_seconds"])
        self._max_packet_chars = int(_DEFAULTS["max_packet_chars"])
        self._max_recovered_chars = int(_DEFAULTS["max_recovered_chars"])
        self._max_injected_chars = int(_DEFAULTS["max_injected_chars"])
        self._index_file = str(_DEFAULTS["index_file"])
        self._index_path = self._hermes_home / self._index_file
        self._redact_enabled = bool(_DEFAULTS["redact"])
        self._last_compaction_short_id_by_session: Dict[str, str] = {}

    @property
    def name(self) -> str:
        return "mempalace"

    def is_available(self) -> bool:
        cfg = self._load_provider_config()
        if not self._truthy(cfg.get("enabled", False)):
            return False
        self._configure(cfg)
        return bool(
            self._resolve_tool_handler(self._save_tool_name)
            and self._resolve_tool_handler(self._recover_tool_name)
        )

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id or ""
        hermes_home = kwargs.get("hermes_home")
        if hermes_home:
            self._hermes_home = Path(str(hermes_home)).expanduser()
        cfg = self._load_provider_config()
        self._configure(cfg)
        index_path = Path(self._index_file).expanduser()
        if not index_path.is_absolute():
            index_path = self._hermes_home / index_path
        self._index_path = index_path
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._active = bool(
            self._truthy(cfg.get("enabled", False))
            and self._resolve_tool_handler(self._save_tool_name)
            and self._resolve_tool_handler(self._recover_tool_name)
        )

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return []

    def system_prompt_block(self) -> str:
        if not self._active:
            return ""
        return (
            "# MemPalace Compaction Continuity\n"
            "Active. Before context compaction, Hermes saves a redacted structured continuity packet to MemPalace. "
            "After compaction, Hermes recovers and reviews the latest packet, then injects a concise recall block. "
            "Use the compacted summary first; when details are unclear, never assume—consult or recover "
            "the referenced MemPalace entry, then verify against current files/tools. Never save secrets, "
            "wallet keys, API keys, raw logs, or raw transcripts."
        )

    def on_pre_compress(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        if not self._active:
            return ""
        session_id = str(kwargs.get("session_id") or self._session_id or "unknown")
        model = str(kwargs.get("model") or "")
        packet_kwargs = dict(kwargs)
        packet_kwargs.pop("session_id", None)
        packet_kwargs.pop("model", None)
        packet = self._build_compaction_packet(
            messages,
            session_id=session_id,
            model=model,
            **packet_kwargs,
        )
        packet_hash = hashlib.sha256(packet.encode("utf-8", errors="replace")).hexdigest()
        created_at = self._now()
        payload = {
            "session_name": f"Hermes compaction {session_id} {created_at}",
            "agent": "hermes-agent",
            "status": "pre_compaction_continuity_saved",
            "outcome": "in_progress",
            "conversation_context": packet,
            "decisions": self._extract_section_items(packet, "Decisions and constraints", limit=8),
            "next_steps": self._extract_section_items(packet, "Next steps / remaining work", limit=8),
            "files": [item[2:] if item.startswith("- ") else item for item in self._extract_section_items(packet, "Files and artifacts mentioned", limit=12)],
            "blockers": self._extract_section_items(packet, "Open blockers / unclear items", limit=8),
        }
        short_id = ""
        try:
            raw_result = self._call_tool(self._save_tool_name, payload)
            short_id = self._extract_short_id(raw_result)
            if not short_id:
                minimal = {k: payload[k] for k in (
                    "session_name", "agent", "status", "outcome", "conversation_context"
                )}
                raw_result = self._call_tool(self._save_tool_name, minimal)
                short_id = self._extract_short_id(raw_result)
        except Exception:
            logger.debug("MemPalace pre-compression save failed", exc_info=True)
            return ""
        if not short_id:
            return ""
        self._last_compaction_short_id_by_session[session_id] = short_id
        self._append_index({
            "event": "pre_compress_saved",
            "created_at": created_at,
            "session_id": session_id,
            "new_session_id": "",
            "short_id": short_id,
            "packet_sha256": packet_hash,
            "model": model,
            "reason": str(kwargs.get("reason") or "compression"),
        })
        return (
            f"MemPalace pre-compaction entry saved: {short_id}.\n"
            "Structured redacted continuity packet was saved before compression. "
            "Preserve this id in the compacted summary and recover it if details are unclear."
        )

    def on_post_compress(self, compressed_messages: List[Dict[str, Any]], **kwargs) -> str:
        if not self._active:
            return ""
        parent_session_id = str(kwargs.get("parent_session_id") or "")
        session_id = str(kwargs.get("session_id") or self._session_id or "")
        short_id = self._last_compaction_short_id_by_session.get(parent_session_id) or self._latest_short_id(parent_session_id)
        if not short_id:
            return ""
        try:
            raw_result = self._call_tool(self._recover_tool_name, {"short_id": short_id})
            recovered = self._result_to_text(raw_result)
        except Exception:
            logger.debug("MemPalace post-compression recover failed", exc_info=True)
            return (
                f"MemPalace compaction detail reference: {short_id}.\n"
                "Recovery failed in this process; if details are unclear, recover this MemPalace entry before assuming."
            )
        recovered = self._redact(recovered) if self._redact_enabled else recovered
        reviewed = self._review_recovered_context(recovered, short_id=short_id, parent_session_id=parent_session_id)
        reviewed = self._clamp(reviewed, self._max_injected_chars)
        self._append_index({
            "event": "post_compress_recovered",
            "created_at": self._now(),
            "parent_session_id": parent_session_id,
            "session_id": session_id,
            "short_id": short_id,
        })
        return reviewed

    def _load_provider_config(self) -> Dict[str, Any]:
        try:
            from hermes_cli.config import load_config

            cfg = load_config()
            memory = cfg.get("memory") or {}
            mempalace = memory.get("mempalace") or {}
            compaction = mempalace.get("compaction_continuity") or {}
            if not compaction and any(k in mempalace for k in _DEFAULTS):
                compaction = mempalace
            return {**_DEFAULTS, **(compaction or {})}
        except Exception:
            return dict(_DEFAULTS)

    def _configure(self, cfg: Dict[str, Any]) -> None:
        merged = {**_DEFAULTS, **(cfg or {})}
        self._save_tool_name = str(merged.get("save_tool") or _DEFAULTS["save_tool"])
        self._recover_tool_name = str(merged.get("recover_tool") or _DEFAULTS["recover_tool"])
        self._tool_aliases = self._truthy(merged.get("tool_aliases", True))
        self._tool_timeout_seconds = float(merged.get("tool_timeout_seconds") or _DEFAULTS["tool_timeout_seconds"])
        self._max_packet_chars = int(merged.get("max_packet_chars") or _DEFAULTS["max_packet_chars"])
        self._max_recovered_chars = int(merged.get("max_recovered_chars") or _DEFAULTS["max_recovered_chars"])
        self._max_injected_chars = int(merged.get("max_injected_chars") or _DEFAULTS["max_injected_chars"])
        self._index_file = str(merged.get("index_file") or _DEFAULTS["index_file"])
        self._redact_enabled = self._truthy(merged.get("redact", True))

    def _resolve_tool_handler(self, tool_name: str):
        try:
            from tools.mcp_tool import discover_mcp_tools

            discover_mcp_tools()
        except Exception:
            logger.debug("MemPalace MCP discovery failed", exc_info=True)
        candidates = [tool_name]
        if self._tool_aliases:
            for alias in self._tool_alias_candidates(tool_name):
                if alias not in candidates:
                    candidates.append(alias)
        try:
            from tools.registry import registry

            for candidate in candidates:
                entry = registry.get_entry(candidate)
                if entry and entry.handler:
                    return entry.handler
        except Exception:
            logger.debug("MemPalace tool lookup failed", exc_info=True)
        return None

    def _tool_alias_candidates(self, tool_name: str) -> List[str]:
        aliases: List[str] = []
        if tool_name.startswith("mcp_mempalace_"):
            aliases.append(tool_name.replace("mcp_mempalace_", "mcp_mempalace_mempalace_", 1))
        if tool_name.endswith("_save"):
            aliases.extend(["mcp_mempalace_save", "mcp_mempalace_mempalace_save"])
        if tool_name.endswith("_recover"):
            aliases.extend(["mcp_mempalace_recover", "mcp_mempalace_mempalace_recover"])
        return aliases

    def _call_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        handler = self._resolve_tool_handler(tool_name)
        if not handler:
            raise RuntimeError(f"MemPalace MCP tool not available: {tool_name}")
        timeout = max(0.0, float(self._tool_timeout_seconds or 0.0))
        if timeout <= 0:
            return handler(args)
        results: "queue.Queue[Any]" = queue.Queue(maxsize=1)

        def _target() -> None:
            try:
                results.put((True, handler(args)), block=False)
            except Exception as exc:  # pragma: no cover - exercised through caller paths
                try:
                    results.put((False, exc), block=False)
                except Exception:
                    pass

        thread = threading.Thread(target=_target, name=f"mempalace-{tool_name}", daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError(f"MemPalace MCP tool timed out after {timeout:.1f}s: {tool_name}")
        ok, value = results.get_nowait()
        if ok:
            return value
        raise value

    def _build_compaction_packet(
        self,
        messages: List[Dict[str, Any]],
        *,
        session_id: str,
        model: str = "",
        **kwargs,
    ) -> str:
        created_at = self._now()
        focus_topic = str(kwargs.get("focus_topic") or "none")
        files: List[str] = []
        commands: List[str] = []
        goals: List[str] = []
        decisions: List[str] = []
        blockers: List[str] = []
        next_steps: List[str] = []
        tests: List[str] = []

        for message in messages or []:
            role = str(message.get("role") or "unknown").lower()
            text = self._message_text(message)
            if not text.strip():
                continue
            text = self._redact(text) if self._redact_enabled else text
            files.extend(self._extract_files(text, limit=20))
            commands.extend(self._extract_commands(text, limit=20))
            if role != "tool":
                goals.extend(self._extract_matching_lines(text, _GOAL_RE, limit=3))
                decisions.extend(self._extract_matching_lines(text, _DECISION_RE, limit=3))
                blockers.extend(self._extract_matching_lines(text, _BLOCKER_RE, limit=3))
                next_steps.extend(self._extract_matching_lines(text, _NEXT_RE, limit=3))
            tests.extend(self._extract_matching_lines(text, _TEST_RE, limit=3))

        sections: List[str] = [
            "MemPalace Hermes pre-compaction continuity packet",
            f"session_id: {session_id}",
            f"created_at: {created_at}",
            f"model: {model}",
            f"focus_topic: {focus_topic}",
            "source: hermes context compression",
            "safety: redacted structured fields only; not raw transcript; no raw logs; no secrets/wallet material intended",
            "",
            "Current task / goal candidates:",
            *self._bullets(self._dedupe(goals)[:8]),
            "",
            "Decisions and constraints:",
            *self._bullets(self._dedupe(decisions)[:8]),
            "",
            "Files and artifacts mentioned:",
            *self._bullets(self._dedupe(files)[:12]),
            "",
            "Commands/tests/verification mentioned:",
            *self._bullets(self._dedupe(commands + tests)[:12]),
            "",
            "Open blockers / unclear items:",
            *self._bullets(self._dedupe(blockers)[:8]),
            "",
            "Next steps / remaining work:",
            *self._bullets(self._dedupe(next_steps)[:8]),
            "",
            "Instruction for future model:",
            "Use compacted summary first. If details are unclear, recover this MemPalace entry and inspect these structured details before assuming.",
        ]
        return self._clamp("\n".join(sections), self._max_packet_chars)

    def _review_recovered_context(self, recovered: str, *, short_id: str, parent_session_id: str) -> str:
        recovered = self._clamp(recovered, self._max_recovered_chars)
        section_names = [
            "Current task / goal candidates",
            "Decisions and constraints",
            "Files and artifacts mentioned",
            "Commands/tests/verification mentioned",
            "Open blockers / unclear items",
            "Next steps / remaining work",
        ]
        lines = [
            "MemPalace compaction detail reviewed.",
            f"short_id: {short_id}",
            f"source: pre-compaction continuity packet for parent session {parent_session_id or 'unknown'}",
            "use_policy: Use the compacted summary first. If details conflict, prefer verified tool/file state. If details are missing or unclear, consult/recover this MemPalace entry before assuming; never assume.",
            "",
            "Reviewed structured continuity:",
        ]
        any_items = False
        for section in section_names:
            items = self._extract_section_items(recovered, section, limit=5)
            if not items:
                continue
            any_items = True
            lines.append(f"{section}:")
            lines.extend(items)
        if not any_items:
            lines.append("- No structured fields were recovered into the compacted context; recover the MemPalace entry directly if more detail is needed.")
        return "\n".join(lines)

    def _redact(self, text: str) -> str:
        redacted = str(text or "")
        try:
            from agent.redact import redact_sensitive_text

            redacted = redact_sensitive_text(redacted, force=True)
        except Exception:
            pass
        for pattern, replacement in _SECRET_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        return redacted

    def _message_text(self, message: Dict[str, Any]) -> str:
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        try:
            return json.dumps(content, ensure_ascii=False, default=str)
        except Exception:
            return str(content)

    def _extract_short_id(self, raw_result: Any) -> str:
        text = self._result_to_text(raw_result)
        try:
            obj = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
            stack = [obj]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    sid = cur.get("short_id") or cur.get("id")
                    if isinstance(sid, str) and _SHORT_ID_RE.fullmatch(sid):
                        return sid
                    stack.extend(cur.values())
                elif isinstance(cur, list):
                    stack.extend(cur)
        except Exception:
            pass
        match = _SHORT_ID_RE.search(text)
        return match.group(0) if match else ""

    def _result_to_text(self, raw_result: Any) -> str:
        if raw_result is None:
            return ""
        if not isinstance(raw_result, str):
            return json.dumps(raw_result, ensure_ascii=False, default=str)
        try:
            parsed = json.loads(raw_result)
        except Exception:
            return raw_result
        if isinstance(parsed, dict) and "result" in parsed:
            result = parsed["result"]
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False, indent=2, default=str)
        return json.dumps(parsed, ensure_ascii=False, indent=2, default=str)

    def _append_index(self, record: Dict[str, Any]) -> None:
        try:
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            with self._index_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        except Exception:
            logger.debug("MemPalace compaction index append failed", exc_info=True)

    def _latest_short_id(self, parent_session_id: str = "") -> str:
        try:
            if not self._index_path.exists():
                return ""
            latest = ""
            with self._index_path.open("rb") as fh:
                try:
                    fh.seek(0, 2)
                    end = fh.tell()
                    fh.seek(max(0, end - 256_000))
                    if fh.tell() > 0:
                        fh.readline()
                    data = fh.read().decode("utf-8", errors="replace")
                except Exception:
                    data = self._index_path.read_text(encoding="utf-8", errors="replace")
            for line in data.splitlines():
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if parent_session_id and record.get("session_id") != parent_session_id:
                    continue
                if record.get("short_id"):
                    latest = str(record["short_id"])
            return latest
        except Exception:
            return ""

    @staticmethod
    def _truthy(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    @staticmethod
    def _clamp(text: str, limit: int) -> str:
        text = str(text or "")
        limit = max(0, int(limit or 0))
        if not limit or len(text) <= limit:
            return text[:limit] if limit else ""
        marker = "\n...[truncated]"
        keep = max(0, limit - len(marker))
        return text[:keep] + marker

    @staticmethod
    def _single_line(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()[:500]

    @staticmethod
    def _dedupe(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for item in items:
            if not item or item in seen:
                continue
            seen.add(item)
            out.append(item)
        return out

    @staticmethod
    def _bullets(items: List[str]) -> List[str]:
        return [f"- {item}" for item in items if item and item != "- none detected"] or ["- none detected"]

    def _extract_files(self, text: str, limit: int = 12) -> List[str]:
        return self._dedupe(_FILE_RE.findall(text or ""))[:limit]

    def _extract_commands(self, text: str, limit: int = 12) -> List[str]:
        return [self._single_line(match) for match in _COMMAND_RE.findall(text or "")][:limit]

    def _extract_matching_lines(self, text: str, pattern: re.Pattern[str], limit: int = 8) -> List[str]:
        matches = []
        for line in str(text or "").splitlines():
            if pattern.search(line):
                matches.append(self._structured_line(line, pattern))
            if len(matches) >= limit:
                break
        return matches

    def _structured_line(self, text: str, pattern: re.Pattern[str]) -> str:
        """Return a short non-verbatim field around the matched signal.

        Continuity packets must preserve operational detail without storing raw
        transcript/log tails. Keep the sentence containing the signal and drop
        later unrelated prose from the same message line.
        """
        line = self._single_line(text)
        match = pattern.search(line)
        if not match:
            return line[:220]
        # Prefer the sentence/segment containing the matched keyword. This
        # avoids preserving arbitrary transcript tail after a useful signal.
        boundaries = [m.end() for m in re.finditer(r"[.!?;]\s+", line)]
        start = 0
        for boundary in boundaries:
            if boundary <= match.start():
                start = boundary
            else:
                end = boundary
                break
        else:
            end = min(len(line), match.start() + 220)
        segment = line[start:end].strip()
        return segment[:220]

    def _extract_section_items(self, text: str, section_name: str, limit: int = 8) -> List[str]:
        pattern = re.compile(rf"^{re.escape(section_name)}:\s*$", re.MULTILINE)
        match = pattern.search(text or "")
        if not match:
            return []
        start = match.end()
        next_match = _SECTION_RE.search(text, start)
        end = next_match.start() if next_match else len(text)
        items: List[str] = []
        for raw_line in text[start:end].splitlines():
            line = raw_line.strip()
            if not line or line == "- none detected":
                continue
            if not line.startswith("- "):
                continue
            items.append(self._single_line(line))
            if len(items) >= limit:
                break
        return items


def register(ctx) -> None:
    ctx.register_memory_provider(MemPalaceMemoryProvider())
