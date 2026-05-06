"""Command-line interface for real-time microphone transcription.

Run with::

    macscribe-realtime --language ja --model small

Press ``Ctrl+C`` to stop. Use ``--output ./out`` to save the transcript and
captured audio when the session ends.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import click
from rich.console import Console

from .core.audio_devices import list_input_devices
from .core.models import DEFAULT_MODEL, MODELS
from .core.streaming import (
    CLI_POLL_INTERVAL_S,
    StreamingConfig,
    StreamingSession,
    StreamingState,
)
from .formatters import VALID_FORMATS, get_formatter

console = Console()

_DEFAULT_FORMATS: tuple[str, ...] = ("txt",)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--model",
    "-m",
    type=click.Choice(list(MODELS.keys())),
    default=DEFAULT_MODEL,
    show_default=True,
    help="Whisper model size.",
)
@click.option(
    "--language",
    "-l",
    type=str,
    default=None,
    help="Language code (e.g. ja, en). Auto-detect if not given.",
)
@click.option(
    "--vad",
    type=click.Choice(["volume", "silero_onnx"]),
    default="volume",
    show_default=True,
    help="VAD method. silero_onnx is more accurate but downloads a model.",
)
@click.option(
    "--volume-threshold-db",
    type=float,
    default=-50.0,
    show_default=True,
    help="Volume VAD threshold (dBFS). Lower = more sensitive.",
)
@click.option(
    "--device",
    type=str,
    default=None,
    help="Input device name. Use --list-devices to enumerate.",
)
@click.option(
    "--list-devices",
    is_flag=True,
    help="List available input devices and exit.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory to save transcript files when the session ends.",
)
@click.option(
    "--format",
    "-f",
    "formats",
    multiple=True,
    type=click.Choice(sorted(VALID_FORMATS) + ["wav"]),
    default=_DEFAULT_FORMATS,
    show_default=True,
    help="Output format(s). 'wav' saves the captured audio.",
)
def cli(
    model: str,
    language: Optional[str],
    vad: str,
    volume_threshold_db: float,
    device: Optional[str],
    list_devices: bool,
    output: Optional[Path],
    formats: tuple[str, ...],
) -> None:
    """Real-time microphone transcription via MLX Whisper.

    Examples:

        macscribe-realtime --language ja --model small

        macscribe-realtime --vad silero_onnx --output ./out --format txt --format wav

        macscribe-realtime --list-devices
    """
    if list_devices:
        names = list_input_devices()
        if not names:
            console.print("[yellow]No input devices found.[/yellow]")
            return
        console.print("[bold cyan]Available input devices:[/bold cyan]")
        for name in names:
            console.print(f"  • {name}")
        return

    config = StreamingConfig(
        model_name=model,
        language=language,
        vad_kind=vad,
        volume_threshold_db=volume_threshold_db,
        input_device=device,
    )
    session = StreamingSession(config)

    console.print("\n[bold cyan]MacScribe Realtime[/bold cyan]")
    console.print(
        f"  Model: [green]{model}[/green]   "
        f"Language: [green]{language or 'auto'}[/green]   "
        f"VAD: [green]{vad}[/green]"
    )
    console.print(f"  Device: [green]{device or 'system default'}[/green]")
    console.print("[dim]  Press Ctrl+C to stop.[/dim]\n")

    session.start()
    if session.state == StreamingState.ERROR:
        for err in session.drain_errors():
            console.print(f"[red]{err.kind}: {err.message}[/red]")
        return

    try:
        while session.state in (
            StreamingState.RUNNING,
            StreamingState.STARTING,
            StreamingState.PAUSED,
        ):
            for tr in session.drain_results():
                console.print(f"[dim]{tr.start:7.1f}s[/dim]  {tr.text}")
            for err in session.drain_errors():
                console.print(f"[red]{err.kind}: {err.message}[/red]")
            time.sleep(CLI_POLL_INTERVAL_S)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping…[/yellow]")
    finally:
        session.stop()
        for tr in session.drain_results():
            console.print(f"[dim]{tr.start:7.1f}s[/dim]  {tr.text}")

    if output:
        _save_outputs(session, output, formats)


def _save_outputs(
    session: StreamingSession,
    out_dir: Path,
    formats: tuple[str, ...],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_dict = session.transcript.to_result_dict()
    base = f"realtime-{timestamp}"

    for fmt in formats:
        if fmt == "wav":
            if not session.transcript.has_audio():
                console.print("[yellow]No audio captured — skipping WAV.[/yellow]")
                continue
            path = out_dir / f"{base}.wav"
            path.write_bytes(session.transcript.to_wav_bytes())
            console.print(f"[green]✓[/green] WAV : {path}")
        else:
            formatter = get_formatter(fmt)
            path = out_dir / f"{base}{formatter.extension}"
            formatter.save(result_dict, path)
            console.print(f"[green]✓[/green] {fmt.upper():4s}: {path}")


def main() -> None:
    try:
        cli()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")


if __name__ == "__main__":
    main()
