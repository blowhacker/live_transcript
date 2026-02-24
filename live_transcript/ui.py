"""Terminal UI using Textual — split-pane layout for live transcript and AI analysis."""

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Footer, Header, RichLog, Static


class PanelHeader(Static):
    """A styled panel header."""

    DEFAULT_CSS = """
    PanelHeader {
        dock: top;
        height: 1;
        background: $accent;
        color: $text;
        text-style: bold;
        padding: 0 1;
    }
    """


# Custom messages for thread-safe UI updates
class TranscriptMessage(Message):
    def __init__(self, text: str, speaker: int | None = None):
        super().__init__()
        self.text = text
        self.speaker = speaker


class NotesMessage(Message):
    def __init__(self, text: str, streaming: bool = False):
        super().__init__()
        self.text = text
        self.streaming = streaming


class JargonMessage(Message):
    def __init__(self, text: str, streaming: bool = False):
        super().__init__()
        self.text = text
        self.streaming = streaming


class IdeasMessage(Message):
    def __init__(self, text: str, streaming: bool = False):
        super().__init__()
        self.text = text
        self.streaming = streaming


class TranscriptUI(App):
    """Live transcript TUI with split-pane layout."""

    CSS = """
    Screen {
        layout: horizontal;
    }

    #left-pane {
        width: 1fr;
        border-right: solid $accent;
    }

    #right-pane {
        width: 1fr;
    }

    #transcript-log {
        height: 1fr;
    }

    #notes-panel {
        height: 1fr;
        border-bottom: solid $surface-lighten-2;
    }

    #jargon-panel {
        height: auto;
        max-height: 30%;
        border-bottom: solid $surface-lighten-2;
    }

    #ideas-panel {
        height: auto;
        max-height: 30%;
    }

    RichLog {
        height: 1fr;
        scrollbar-size: 1 1;
    }

    .panel-content {
        height: 1fr;
        padding: 0 1;
        overflow-y: auto;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("e", "export", "Export Notes"),
        Binding("p", "toggle_pause", "Pause/Resume"),
        Binding("n", "force_notes", "Generate Notes"),
        Binding("j", "force_jargon", "Find Jargon"),
        Binding("i", "force_ideas", "Surface Ideas"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._paused = False
        # Callbacks set by the orchestrator
        self.on_export = None
        self.on_pause_toggle = None
        self.on_force_analysis = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="left-pane"):
                yield PanelHeader("Live Transcript")
                yield RichLog(id="transcript-log", wrap=True, highlight=True, markup=True)
            with Vertical(id="right-pane"):
                with Vertical(id="notes-panel"):
                    yield PanelHeader("Meeting Notes")
                    yield RichLog(id="notes-log", wrap=True, highlight=True, markup=True, classes="panel-content")
                with Vertical(id="jargon-panel"):
                    yield PanelHeader("Jargon Glossary")
                    yield RichLog(id="jargon-log", wrap=True, highlight=True, markup=True, classes="panel-content")
                with Vertical(id="ideas-panel"):
                    yield PanelHeader("Ideas & Insights")
                    yield RichLog(id="ideas-log", wrap=True, highlight=True, markup=True, classes="panel-content")
        yield Footer()

    # Handle custom messages — these are thread-safe
    def on_transcript_message(self, message: TranscriptMessage) -> None:
        log = self.query_one("#transcript-log", RichLog)
        if message.speaker is not None:
            log.write(f"[bold cyan]Speaker {message.speaker}:[/] {message.text}")
        else:
            log.write(message.text)

    def on_notes_message(self, message: NotesMessage) -> None:
        log = self.query_one("#notes-log", RichLog)
        if not message.streaming:
            log.clear()
            log.write(message.text)

    def on_jargon_message(self, message: JargonMessage) -> None:
        log = self.query_one("#jargon-log", RichLog)
        if not message.streaming:
            log.clear()
            log.write(message.text)

    def on_ideas_message(self, message: IdeasMessage) -> None:
        log = self.query_one("#ideas-log", RichLog)
        if not message.streaming:
            log.clear()
            log.write(message.text)

    def add_transcript(self, text: str, speaker: int | None = None) -> None:
        """Thread-safe: post a transcript update."""
        self.post_message(TranscriptMessage(text, speaker))

    def update_notes(self, text: str, streaming: bool = False) -> None:
        self.post_message(NotesMessage(text, streaming))

    def update_jargon(self, text: str, streaming: bool = False) -> None:
        self.post_message(JargonMessage(text, streaming))

    def update_ideas(self, text: str, streaming: bool = False) -> None:
        self.post_message(IdeasMessage(text, streaming))

    def action_export(self) -> None:
        if self.on_export:
            self.on_export()
        self.notify("Notes exported!")

    def action_toggle_pause(self) -> None:
        self._paused = not self._paused
        if self.on_pause_toggle:
            self.on_pause_toggle(self._paused)
        status = "paused" if self._paused else "resumed"
        self.notify(f"Transcription {status}")

    def action_force_notes(self) -> None:
        if self.on_force_analysis:
            self.on_force_analysis("notes")

    def action_force_jargon(self) -> None:
        if self.on_force_analysis:
            self.on_force_analysis("jargon")

    def action_force_ideas(self) -> None:
        if self.on_force_analysis:
            self.on_force_analysis("ideas")
