# Live Transcript

Real-time meeting transcription with AI-powered notes, jargon definitions, and idea surfacing.

Captures system audio (e.g., from Zoom), transcribes via Deepgram, and uses Claude to generate live meeting notes.

## Requirements

- macOS 13+
- Python 3.11+
- Xcode command line tools (for Swift compilation)
- API keys: `ANTHROPIC_API_KEY`, `DEEPGRAM_API_KEY`

## Setup

```bash
# Build the Swift audio capture helper
cd audio_capture && swift build -c release && cd ..

# Install Python dependencies
uv venv && uv pip install -e .

# Set API keys
export ANTHROPIC_API_KEY="your-key"
export DEEPGRAM_API_KEY="your-key"
```

## Usage

```bash
# Activate the virtual environment
source .venv/bin/activate

# Capture all system audio
live-transcript

# Capture audio from a specific app
live-transcript --app Zoom

# Adjust LLM analysis interval (default: 30s)
live-transcript --interval 20
```

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `q` | Quit |
| `e` | Export notes to file |
| `p` | Pause/Resume transcription |
| `n` | Force generate meeting notes |
| `j` | Force identify jargon |
| `i` | Force surface ideas |

## Architecture

```
Audio Capture (Swift/ScreenCaptureKit)
  → Deepgram STT (WebSocket streaming)
    → Transcript Accumulator
      → Claude LLM (periodic analysis)
        → Terminal UI (Textual)
```

## Notes

- The first time you run the audio capture, macOS will prompt for Screen Recording permission.
- Logs are written to `live_transcript.log`.
- Exported notes go to the `exports/` directory.
