"""Audio capture — microphone (sounddevice) or system audio (Swift helper)."""

import asyncio
import logging
import os
from pathlib import Path

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

# Size of audio chunks to read at a time (100ms of 16kHz 16-bit mono PCM)
CHUNK_SIZE = 16000 * 2 * 100 // 1000  # 3200 bytes = 100ms


def get_audio_capture_binary() -> Path:
    """Locate the compiled AudioCapture binary."""
    # Look relative to this package
    project_root = Path(__file__).parent.parent
    build_path = project_root / "audio_capture" / ".build" / "release" / "AudioCapture"
    if build_path.exists():
        return build_path
    debug_path = project_root / "audio_capture" / ".build" / "debug" / "AudioCapture"
    if debug_path.exists():
        return debug_path
    raise FileNotFoundError(
        "AudioCapture binary not found. Build it first:\n"
        "  cd audio_capture && swift build -c release"
    )


class AudioCaptureProcess:
    """Manages the Swift AudioCapture subprocess and streams PCM audio chunks."""

    def __init__(self, app_name: str | None = None):
        self.app_name = app_name
        self._process: asyncio.subprocess.Process | None = None
        self._running = False

    async def start(self) -> None:
        """Start the audio capture subprocess."""
        binary = get_audio_capture_binary()
        cmd = [str(binary)]
        if self.app_name:
            cmd.extend(["--app", self.app_name])

        logger.info("Starting audio capture: %s", " ".join(cmd))
        self._process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._running = True

        # Log stderr in background
        asyncio.create_task(self._read_stderr())

    async def _read_stderr(self) -> None:
        """Read and log stderr from the capture process."""
        assert self._process and self._process.stderr
        while True:
            line = await self._process.stderr.readline()
            if not line:
                break
            logger.info("[AudioCapture] %s", line.decode().strip())

    async def read_chunk(self) -> bytes | None:
        """Read a chunk of PCM audio data. Returns None when stream ends."""
        if not self._process or not self._process.stdout:
            return None
        data = await self._process.stdout.read(CHUNK_SIZE)
        if not data:
            self._running = False
            return None
        return data

    async def stop(self) -> None:
        """Stop the audio capture subprocess."""
        self._running = False
        if self._process:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self._process.kill()
                await self._process.wait()
            self._process = None
            logger.info("Audio capture stopped")

    @property
    def is_running(self) -> bool:
        return self._running and self._process is not None and self._process.returncode is None


class MicrophoneCapture:
    """Captures audio from the default microphone using sounddevice."""

    def __init__(self):
        self._stream: sd.InputStream | None = None
        self._running = False
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

    def _audio_callback(self, indata, frames, time_info, status):
        """sounddevice callback — converts float32 to int16 and pushes to async queue."""
        if status:
            logger.warning("Audio status: %s", status)
        if self._loop and self._running:
            # Convert float32 [-1,1] to int16 PCM bytes
            int16_data = (indata[:, 0] * 32767).astype(np.int16).tobytes()
            self._loop.call_soon_threadsafe(self._queue.put_nowait, int16_data)

    async def start(self) -> None:
        """Start microphone capture."""
        self._loop = asyncio.get_running_loop()
        self._stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=1600,  # 100ms at 16kHz
            callback=self._audio_callback,
        )
        self._running = True
        self._stream.start()
        logger.info("Microphone capture started")

    async def read_chunk(self) -> bytes | None:
        """Read a chunk of PCM audio data from the microphone."""
        if not self._running:
            return None
        try:
            return await self._queue.get()
        except asyncio.CancelledError:
            return None

    async def stop(self) -> None:
        """Stop microphone capture."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Microphone capture stopped")

    @property
    def is_running(self) -> bool:
        return self._running
