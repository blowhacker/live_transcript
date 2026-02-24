"""Claude LLM processor for generating meeting notes, jargon definitions, and ideas."""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from enum import Enum

import anthropic

logger = logging.getLogger(__name__)


class AnalysisMode(Enum):
    NOTES = "notes"
    JARGON = "jargon"
    IDEAS = "ideas"


PROMPTS = {
    AnalysisMode.NOTES: """You are a meeting assistant. Analyze the following transcript excerpt and produce concise meeting notes.

Focus on:
- Key discussion points
- Decisions made
- Action items (with owners if mentioned)
- Important questions raised

{previous_context}

Transcript:
{transcript}

Produce clear, bulleted meeting notes. Be concise.""",
    AnalysisMode.JARGON: """You are a technical glossary assistant. Review the following transcript and identify any domain-specific jargon, acronyms, or technical terms.

For each term, provide a brief, clear definition that someone new to this domain would understand.

{previous_context}

Transcript:
{transcript}

Format as:
- **Term**: Definition

Only include terms that are genuinely domain-specific or might be unfamiliar. Skip common words.""",
    AnalysisMode.IDEAS: """You are a creative thinking assistant sitting in on a meeting. Review the following transcript and surface:

- Novel ideas or suggestions worth exploring further
- Connections between topics that participants might not have noticed
- Potential improvements or optimizations mentioned in passing
- Questions that weren't asked but could be valuable

{previous_context}

Transcript:
{transcript}

Be concise and insightful. Only surface genuinely interesting observations.""",
}


@dataclass
class AnalysisResult:
    mode: AnalysisMode
    content: str
    is_streaming: bool = False


class LLMProcessor:
    """Periodically analyzes transcript chunks with Claude."""

    def __init__(
        self,
        on_result: asyncio.coroutines = None,
        analysis_interval: float = 30.0,
        model: str = "claude-sonnet-4-20250514",
    ):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is required")

        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model
        self._on_result = on_result
        self._analysis_interval = analysis_interval
        self._running = False
        self._task: asyncio.Task | None = None

        # Running context to avoid repetition
        self._previous_notes: list[str] = []
        self._previous_jargon: list[str] = []
        self._previous_ideas: list[str] = []
        self._mode_cycle = [AnalysisMode.NOTES, AnalysisMode.JARGON, AnalysisMode.IDEAS]
        self._cycle_index = 0

    def start(self, get_transcript: callable) -> None:
        """Start the periodic analysis loop."""
        self._get_transcript = get_transcript
        self._running = True
        self._task = asyncio.create_task(self._analysis_loop())

    async def _analysis_loop(self) -> None:
        """Periodically analyze new transcript content."""
        while self._running:
            await asyncio.sleep(self._analysis_interval)
            if not self._running:
                break

            transcript = self._get_transcript()
            if not transcript:
                continue

            mode = self._mode_cycle[self._cycle_index % len(self._mode_cycle)]
            self._cycle_index += 1

            try:
                await self._analyze(transcript, mode)
            except Exception as e:
                logger.error("LLM analysis error: %s", e)

    async def _analyze(self, transcript: str, mode: AnalysisMode) -> None:
        """Run a single analysis pass with streaming."""
        previous = self._get_previous_context(mode)
        prompt = PROMPTS[mode].format(
            transcript=transcript,
            previous_context=previous,
        )

        logger.info("Running %s analysis (%d chars of transcript)", mode.value, len(transcript))

        full_content = []
        async with self._client.messages.stream(
            model=self._model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                full_content.append(text)
                if self._on_result:
                    # Stream partial results
                    result = AnalysisResult(
                        mode=mode,
                        content=text,
                        is_streaming=True,
                    )
                    await self._on_result(result)

        # Send final complete result
        complete_text = "".join(full_content)
        self._store_context(mode, complete_text)

        if self._on_result:
            result = AnalysisResult(
                mode=mode,
                content=complete_text,
                is_streaming=False,
            )
            await self._on_result(result)

    async def analyze_now(self, transcript: str, mode: AnalysisMode) -> None:
        """Trigger an immediate analysis (e.g., from user action)."""
        await self._analyze(transcript, mode)

    def _get_previous_context(self, mode: AnalysisMode) -> str:
        """Get summary of previous analysis to avoid repetition."""
        storage = {
            AnalysisMode.NOTES: self._previous_notes,
            AnalysisMode.JARGON: self._previous_jargon,
            AnalysisMode.IDEAS: self._previous_ideas,
        }
        items = storage[mode]
        if not items:
            return ""

        # Use only the most recent context to keep prompts manageable
        recent = items[-1]
        label = {
            AnalysisMode.NOTES: "Previous notes (avoid repeating these)",
            AnalysisMode.JARGON: "Previously identified jargon (don't re-define unless meaning has changed)",
            AnalysisMode.IDEAS: "Previously surfaced ideas (find NEW ones)",
        }
        return f"{label[mode]}:\n{recent}"

    def _store_context(self, mode: AnalysisMode, content: str) -> None:
        """Store analysis result for future context."""
        storage = {
            AnalysisMode.NOTES: self._previous_notes,
            AnalysisMode.JARGON: self._previous_jargon,
            AnalysisMode.IDEAS: self._previous_ideas,
        }
        items = storage[mode]
        items.append(content)
        # Keep only last 3 analyses for context
        if len(items) > 3:
            items.pop(0)

    async def stop(self) -> None:
        """Stop the analysis loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("LLM processor stopped")

    def get_latest(self, mode: AnalysisMode) -> str | None:
        """Get the latest analysis result for a given mode."""
        storage = {
            AnalysisMode.NOTES: self._previous_notes,
            AnalysisMode.JARGON: self._previous_jargon,
            AnalysisMode.IDEAS: self._previous_ideas,
        }
        items = storage[mode]
        return items[-1] if items else None
