"""Main orchestrator — wires audio capture, STT, transcript, LLM, and UI together."""

import argparse
import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from .audio import AudioCaptureProcess, MicrophoneCapture
from .llm import AnalysisMode, AnalysisResult, LLMProcessor
from .stt import DeepgramSTT
from .transcript import Segment, TranscriptAccumulator
from .ui import TranscriptUI

logger = logging.getLogger(__name__)


class LiveTranscriptApp:
    """Orchestrates all components of the live transcript system."""

    def __init__(self, app_name: str | None = None, use_mic: bool = False, analysis_interval: float = 30.0):
        self._app_name = app_name
        self._paused = False

        # Create session directory: sessions/2026-02-24_05-30-15/
        self._session_dir = Path("sessions") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._session_dir.mkdir(parents=True, exist_ok=True)

        # Components
        if use_mic:
            self._audio = MicrophoneCapture()
        else:
            self._audio = AudioCaptureProcess(app_name=app_name)
        self._transcript = TranscriptAccumulator()
        self._llm = LLMProcessor(
            on_result=self._on_llm_result,
            analysis_interval=analysis_interval,
        )
        self._stt = DeepgramSTT(on_segment=self._on_transcript_segment)
        self._ui = TranscriptUI()

        # Wire up UI callbacks
        self._ui.on_export = self._export_notes
        self._ui.on_pause_toggle = self._on_pause_toggle
        self._ui.on_force_analysis = self._on_force_analysis

    def _on_transcript_segment(self, segment: Segment) -> None:
        """Handle a new transcript segment from Deepgram."""
        if self._paused:
            return

        self._transcript.add_segment(segment)
        if segment.is_final:
            self._ui.add_transcript(segment.text, segment.speaker)
            self._autosave_transcript()

    async def _on_llm_result(self, result: AnalysisResult) -> None:
        """Handle an LLM analysis result."""
        updaters = {
            AnalysisMode.NOTES: self._ui.update_notes,
            AnalysisMode.JARGON: self._ui.update_jargon,
            AnalysisMode.IDEAS: self._ui.update_ideas,
        }
        updater = updaters[result.mode]
        updater(result.content, result.is_streaming)
        if not result.is_streaming:
            self._autosave_analysis(result.mode)

    def _on_pause_toggle(self, paused: bool) -> None:
        """Handle pause/resume toggle."""
        self._paused = paused

    def _on_force_analysis(self, mode_str: str) -> None:
        """Handle forced analysis request from UI."""
        mode_map = {
            "notes": AnalysisMode.NOTES,
            "jargon": AnalysisMode.JARGON,
            "ideas": AnalysisMode.IDEAS,
        }
        mode = mode_map.get(mode_str)
        if mode:
            transcript = self._transcript.get_window()
            if transcript:
                asyncio.create_task(self._llm.analyze_now(transcript, mode))

    def _autosave_transcript(self) -> None:
        """Auto-save transcript to session directory."""
        try:
            (self._session_dir / "transcript.txt").write_text(self._transcript.export())
        except Exception as e:
            logger.error("Autosave transcript error: %s", e)

    def _autosave_analysis(self, mode: AnalysisMode) -> None:
        """Auto-save an analysis result to session directory."""
        try:
            latest = self._llm.get_latest(mode)
            if latest:
                (self._session_dir / f"{mode.value}.md").write_text(latest)
        except Exception as e:
            logger.error("Autosave analysis error: %s", e)

    def _export_notes(self) -> None:
        """Export a combined notes file to the session directory."""
        self._autosave_transcript()
        notes_file = self._session_dir / "notes.md"
        sections = []
        for mode in AnalysisMode:
            latest = self._llm.get_latest(mode)
            if latest:
                sections.append(f"## {mode.value.title()}\n\n{latest}")
        notes_file.write_text("\n\n".join(sections))
        logger.info("Exported to %s", self._session_dir)

    async def _audio_pipeline(self) -> None:
        """Run the audio capture → STT pipeline."""
        await self._audio.start()
        await self._stt.start()

        try:
            while self._audio.is_running:
                chunk = await self._audio.read_chunk()
                if chunk is None:
                    break
                if not self._paused:
                    await self._stt.send_audio(chunk)
        finally:
            await self._stt.stop()
            await self._audio.stop()

    async def _run_pipeline(self) -> None:
        """Run the audio + LLM pipeline in the background."""
        # Start LLM processor
        self._llm.start(self._transcript.get_window)

        # Run audio pipeline
        try:
            await self._audio_pipeline()
        finally:
            await self._llm.stop()

    def run(self) -> None:
        """Start the application."""

        async def run_background():
            """Run the pipeline as a background task within the Textual app."""
            try:
                await self._run_pipeline()
            except Exception as e:
                logger.error("Pipeline error: %s", e)

        # Use Textual's async support to run the pipeline alongside the UI
        async def app_main():
            pipeline_task = asyncio.create_task(run_background())
            try:
                await self._ui.run_async()
            finally:
                pipeline_task.cancel()
                try:
                    await pipeline_task
                except asyncio.CancelledError:
                    pass

        asyncio.run(app_main())


def main():
    parser = argparse.ArgumentParser(description="Live meeting transcript with AI analysis")
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Use microphone input instead of system audio capture",
    )
    parser.add_argument(
        "--app",
        type=str,
        default=None,
        help="Name of the app to capture audio from (e.g., 'Zoom'). Captures all system audio if not specified.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=30.0,
        help="Seconds between LLM analysis passes (default: 30)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: WARNING)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[logging.FileHandler("live_transcript.log")],
    )

    app = LiveTranscriptApp(app_name=args.app, use_mic=args.mic, analysis_interval=args.interval)
    app.run()


if __name__ == "__main__":
    main()
