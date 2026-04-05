"""Meeting intelligence: progressive summarization and action item extraction.

Runs periodically during a meeting to produce rolling summaries and action items
from the live transcript, using the configured LLM provider.
"""

import asyncio
import json
import logging
from dataclasses import dataclass

from indexer.llm import query_llm
from indexer.settings import get_settings

logger = logging.getLogger(__name__)

SUMMARY_INTERVAL = 60  # seconds between summary updates
MIN_NEW_ENTRIES = 3     # minimum new entries before re-summarizing


@dataclass
class MeetingIntelligence:
    summary: str = ""
    action_items: list[dict] | None = None
    last_processed_count: int = 0


def _build_summary_prompt(transcript_text: str, previous_summary: str) -> str:
    prompt = (
        "You are a meeting assistant. Generate a concise summary of the meeting so far.\n\n"
    )
    if previous_summary:
        prompt += f"## Previous Summary\n{previous_summary}\n\n"
    prompt += (
        f"## New Transcript\n{transcript_text}\n\n"
        "## Instructions\n"
        "- Update the summary to include the new discussion points\n"
        "- Keep it concise (3-5 paragraphs max)\n"
        "- Highlight key decisions, topics discussed, and open questions\n"
        "- Use present tense\n\n"
        "## Updated Summary"
    )
    return prompt


def _build_action_items_prompt(transcript_text: str) -> str:
    return (
        "You are a meeting assistant. Extract action items from this meeting transcript.\n\n"
        f"## Transcript\n{transcript_text}\n\n"
        "## Instructions\n"
        "- Extract clear action items mentioned in the meeting\n"
        "- For each action item, identify: task description and assignee (if mentioned)\n"
        "- Return ONLY a JSON array of objects with 'text', 'assignee' (or null), and 'completed' (always false) fields\n"
        "- If no action items found, return an empty array []\n"
        "- No other text, just the JSON array\n\n"
        "## Action Items (JSON)"
    )


def _entries_to_text(entries: list[dict], start_from: int = 0) -> str:
    lines = []
    for entry in entries[start_from:]:
        lines.append(f"[{entry['timestamp']}] {entry['speaker']}: {entry['text']}")
    return "\n".join(lines)


async def generate_summary(
    entries: list[dict],
    previous_summary: str = "",
    last_count: int = 0,
) -> str:
    """Generate an updated meeting summary from transcript entries."""
    if len(entries) - last_count < MIN_NEW_ENTRIES:
        return previous_summary

    transcript_text = _entries_to_text(entries, start_from=max(0, last_count - 2))
    prompt = _build_summary_prompt(transcript_text, previous_summary)

    s = get_settings()
    provider = s["llm_provider"]

    try:
        resp = await query_llm(
            prompt=prompt,
            provider=provider,
            api_key=s.get(f"{provider}_api_key", ""),
            model=s.get(f"{provider}_model", ""),
            ollama_url=s.get("ollama_url", "http://localhost:11434"),
        )
        return resp.answer
    except Exception:
        logger.exception("Summary generation failed")
        return previous_summary


async def extract_action_items(entries: list[dict]) -> list[dict]:
    """Extract action items from the full transcript."""
    if len(entries) < 3:
        return []

    transcript_text = _entries_to_text(entries)
    prompt = _build_action_items_prompt(transcript_text)

    s = get_settings()
    provider = s["llm_provider"]

    try:
        resp = await query_llm(
            prompt=prompt,
            provider=provider,
            api_key=s.get(f"{provider}_api_key", ""),
            model=s.get(f"{provider}_model", ""),
            ollama_url=s.get("ollama_url", "http://localhost:11434"),
        )
        # Parse JSON from LLM response
        text = resp.answer.strip()
        # Handle markdown code blocks
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        items = json.loads(text)
        if isinstance(items, list):
            return [
                {"text": item.get("text", ""), "assignee": item.get("assignee"), "completed": False}
                for item in items
                if item.get("text")
            ]
    except (json.JSONDecodeError, Exception):
        logger.exception("Action item extraction failed")

    return []


class MeetingIntelligenceLoop:
    """Background loop that periodically generates summaries and action items."""

    def __init__(self) -> None:
        self._task: asyncio.Task | None = None
        self._intel = MeetingIntelligence()
        self._running = False

    @property
    def intel(self) -> MeetingIntelligence:
        return self._intel

    async def start(self, get_entries: callable, on_update: callable) -> None:
        """Start the intelligence loop.

        Args:
            get_entries: Callable returning the current list of transcript entries.
            on_update: Callable(summary, action_items) called when intelligence is updated.
        """
        self._running = True
        self._intel = MeetingIntelligence()
        self._task = asyncio.create_task(self._loop(get_entries, on_update))

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self, get_entries: callable, on_update: callable) -> None:
        while self._running:
            try:
                await asyncio.sleep(SUMMARY_INTERVAL)

                entries = get_entries()
                if len(entries) <= self._intel.last_processed_count:
                    continue

                # Generate summary and action items in parallel
                summary_task = generate_summary(
                    entries, self._intel.summary, self._intel.last_processed_count
                )
                actions_task = extract_action_items(entries)

                new_summary, new_actions = await asyncio.gather(summary_task, actions_task)

                self._intel.summary = new_summary
                if new_actions:
                    self._intel.action_items = new_actions
                self._intel.last_processed_count = len(entries)

                await on_update(new_summary, self._intel.action_items or [])

                logger.info(
                    "Meeting intelligence updated: %d chars summary, %d action items",
                    len(new_summary),
                    len(self._intel.action_items or []),
                )

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Meeting intelligence loop error")
                await asyncio.sleep(10)
