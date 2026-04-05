"""Transcript session storage.

Persists transcript entries to JSON files, one per session.
Supports session lifecycle: create, append, finalize, list, get, export.
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock

logger = logging.getLogger(__name__)

TRANSCRIPTS_DIR = Path("./transcripts")


@dataclass
class TranscriptSession:
    session_id: str
    started_at: str
    ended_at: str | None = None
    entries: list[dict] = field(default_factory=list)
    summary: str = ""
    action_items: list[dict] = field(default_factory=list)


class TranscriptStore:
    def __init__(self, directory: Path = TRANSCRIPTS_DIR) -> None:
        self._dir = directory
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._active_session: TranscriptSession | None = None

    @property
    def active_session(self) -> TranscriptSession | None:
        return self._active_session

    def start_session(self, session_id: str) -> TranscriptSession:
        """Create a new transcript session."""
        with self._lock:
            self._active_session = TranscriptSession(
                session_id=session_id,
                started_at=datetime.now().isoformat(),
            )
            self._save_active()
            logger.info("Transcript session started: %s", session_id)
            return self._active_session

    def append_entry(self, entry: dict) -> None:
        """Append a transcript entry to the active session."""
        with self._lock:
            if self._active_session is None:
                return
            self._active_session.entries.append(entry)
            # Auto-save every 10 entries
            if len(self._active_session.entries) % 10 == 0:
                self._save_active()

    def update_summary(self, summary: str) -> None:
        """Update the running summary for the active session."""
        with self._lock:
            if self._active_session is None:
                return
            self._active_session.summary = summary
            self._save_active()

    def update_action_items(self, items: list[dict]) -> None:
        """Update action items for the active session."""
        with self._lock:
            if self._active_session is None:
                return
            self._active_session.action_items = items
            self._save_active()

    def end_session(self) -> TranscriptSession | None:
        """Finalize and save the active session."""
        with self._lock:
            if self._active_session is None:
                return None
            self._active_session.ended_at = datetime.now().isoformat()
            self._save_active()
            session = self._active_session
            self._active_session = None
            logger.info("Transcript session ended: %s (%d entries)", session.session_id, len(session.entries))
            return session

    def get_session(self, session_id: str) -> TranscriptSession | None:
        """Load a session from disk."""
        path = self._dir / f"{session_id}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return TranscriptSession(**data)
        except Exception:
            logger.exception("Failed to load session %s", session_id)
            return None

    def list_sessions(self) -> list[dict]:
        """List all saved sessions with metadata (no entries)."""
        sessions = []
        for path in sorted(self._dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sessions.append({
                    "session_id": data["session_id"],
                    "started_at": data["started_at"],
                    "ended_at": data.get("ended_at"),
                    "entry_count": len(data.get("entries", [])),
                    "has_summary": bool(data.get("summary")),
                })
            except Exception:
                continue
        return sessions

    def delete_session(self, session_id: str) -> bool:
        """Delete a saved session."""
        path = self._dir / f"{session_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def export_session(self, session_id: str, fmt: str = "txt") -> str:
        """Export a session as text."""
        session = self.get_session(session_id)
        if session is None:
            return ""

        if fmt == "json":
            return json.dumps(asdict(session), indent=2)

        # Default: plain text
        lines = [f"Meeting Transcript — {session.started_at}", ""]

        if session.summary:
            lines.append("## Summary")
            lines.append(session.summary)
            lines.append("")

        if session.action_items:
            lines.append("## Action Items")
            for item in session.action_items:
                status = "[x]" if item.get("completed") else "[ ]"
                assignee = f" ({item['assignee']})" if item.get("assignee") else ""
                lines.append(f"  {status} {item['text']}{assignee}")
            lines.append("")

        lines.append("## Transcript")
        for entry in session.entries:
            lines.append(f"[{entry['timestamp']}] {entry['speaker']}: {entry['text']}")

        return "\n".join(lines)

    def _save_active(self) -> None:
        """Save the active session to disk."""
        if self._active_session is None:
            return
        path = self._dir / f"{self._active_session.session_id}.json"
        path.write_text(
            json.dumps(asdict(self._active_session), indent=2),
            encoding="utf-8",
        )
