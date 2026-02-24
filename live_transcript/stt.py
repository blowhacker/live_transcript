"""Deepgram streaming speech-to-text via raw websockets (bypasses SDK v6 quirks)."""

import asyncio
import json
import logging
import os
from collections.abc import Callable

import websockets

from .transcript import Segment

logger = logging.getLogger(__name__)

DEEPGRAM_WS_URL = "wss://api.deepgram.com/v1/listen"


class DeepgramSTT:
    """Streams audio to Deepgram and emits transcript segments."""

    def __init__(self, on_segment: Callable[[Segment], None] | None = None):
        api_key = os.environ.get("DEEPGRAM_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPGRAM_API_KEY environment variable is required")

        self._api_key = api_key
        self._on_segment = on_segment
        self._running = False
        self._ws = None
        self._recv_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Open the Deepgram live transcription WebSocket."""
        params = (
            "model=nova-3"
            "&language=en"
            "&smart_format=true"
            "&encoding=linear16"
            "&sample_rate=16000"
            "&channels=1"
            "&diarize=true"
            "&interim_results=true"
            "&utterance_end_ms=1000"
            "&vad_events=true"
            "&endpointing=300"
        )
        url = f"{DEEPGRAM_WS_URL}?{params}"
        headers = {"Authorization": f"Token {self._api_key}"}

        self._ws = await websockets.connect(url, additional_headers=headers)
        self._running = True
        self._recv_task = asyncio.create_task(self._recv_loop())
        logger.info("Deepgram STT connection started")

    async def _recv_loop(self) -> None:
        """Background task that receives and processes messages."""
        try:
            async for raw_msg in self._ws:
                try:
                    msg = json.loads(raw_msg)
                except (json.JSONDecodeError, TypeError):
                    continue

                msg_type = msg.get("type", "")
                if msg_type != "Results":
                    continue

                channel = msg.get("channel", {})
                alternatives = channel.get("alternatives", [])
                if not alternatives:
                    continue

                alt = alternatives[0]
                transcript_text = alt.get("transcript", "")
                if not transcript_text:
                    continue

                is_final = msg.get("is_final", False)

                # Extract speaker from word-level diarization
                speaker = None
                words = alt.get("words", [])
                if words:
                    speaker = words[0].get("speaker")

                segment = Segment(
                    text=transcript_text,
                    speaker=speaker,
                    start_time=msg.get("start", 0.0),
                    end_time=msg.get("start", 0.0) + msg.get("duration", 0.0),
                    is_final=is_final,
                )

                if self._on_segment:
                    self._on_segment(segment)

                if is_final:
                    logger.debug("Final: [Speaker %s] %s", speaker, transcript_text)
        except websockets.ConnectionClosed:
            logger.info("Deepgram WebSocket closed")
        except Exception as e:
            logger.error("Deepgram recv error: %s", e)
        finally:
            self._running = False

    async def send_audio(self, data: bytes) -> None:
        """Send a chunk of PCM audio data to Deepgram."""
        if self._ws and self._running:
            try:
                await self._ws.send(data)
            except websockets.ConnectionClosed:
                self._running = False

    async def stop(self) -> None:
        """Close the Deepgram connection."""
        self._running = False
        if self._ws:
            try:
                # Send close message per Deepgram protocol
                await self._ws.send(json.dumps({"type": "CloseStream"}))
                await asyncio.sleep(0.5)
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._recv_task:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        logger.info("Deepgram STT connection closed")

    @property
    def is_running(self) -> bool:
        return self._running
