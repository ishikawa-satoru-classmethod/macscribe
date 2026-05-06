"""Command-line interface for macscribe."""

from pathlib import Path
from typing import List, Optional

import click
from rich.console import Console

from .core.transcriber import Transcriber
from .core.models import MODELS, DEFAULT_MODEL
from .formatters import get_formatter, VALID_FORMATS

console = Console()


@click.command()
@click.argument(
    'input_files',
    nargs=-1,
    required=True,
    type=click.Path(exists=True, path_type=Path)
)
@click.option(
    '--model', '-m',
    type=click.Choice(list(MODELS.keys())),
    default=DEFAULT_MODEL,
    help=f'Model size to use (default: {DEFAULT_MODEL})'
)
@click.option(
    '--language', '-l',
    type=str,
    default=None,
    help='Language code (e.g., en, ja). Auto-detect if not specified.'
)
@click.option(
    '--format', '-f',
    'formats',
    multiple=True,
    type=click.Choice(sorted(VALID_FORMATS)),
    default=['txt'],
    help='Output format(s). Can be specified multiple times.'
)
@click.option(
    '--output', '-o',
    type=click.Path(path_type=Path),
    default=Path('./output'),
    help='Output directory (default: ./output)'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='Show detailed progress'
)
@click.option(
    '--list-models',
    is_flag=True,
    help='List available models and exit'
)
@click.option(
    '--list-languages',
    is_flag=True,
    help='List supported languages and exit'
)
@click.option(
    '--no-auto-update',
    is_flag=True,
    help='Disable automatic model updates'
)
def cli(
    input_files: tuple,
    model: str,
    language: Optional[str],
    formats: tuple,
    output: Path,
    verbose: bool,
    list_models: bool,
    list_languages: bool,
    no_auto_update: bool
) -> None:
    """Transcribe video and audio files using MLX Whisper.

    Supports multiple input files and output formats.

    Examples:

        # Basic usage
        macscribe input.mp4

        # Specify model and language
        macscribe input.mp4 --model medium --language ja

        # Multiple output formats
        macscribe input.mp4 --format txt --format srt --format vtt

        # Process multiple files
        macscribe video1.mp4 video2.mp4 audio.mp3

        # Specify output directory
        macscribe input.mp4 --output ./subtitles
    """
    # Handle list options
    if list_models:
        console.print("\n[bold cyan]Available Models:[/bold cyan]")
        for name, info in MODELS.items():
            default = " (default)" if name == DEFAULT_MODEL else ""
            console.print(
                f"  [green]{name}[/green]{default}: "
                f"{info.description} (~{info.size_mb}MB)"
            )
        return

    if list_languages:
        transcriber = Transcriber()
        languages = transcriber.get_supported_languages()
        console.print("\n[bold cyan]Supported Languages:[/bold cyan]")
        console.print(", ".join(languages))
        return

    # Validate inputs
    if not input_files:
        console.print("[red]Error: No input files provided[/red]")
        return

    # Convert formats tuple to list
    formats_list = list(formats) if formats else ['txt']

    # Create output directory
    output.mkdir(parents=True, exist_ok=True)

    # Initialize macscribe
    console.print(f"\n[bold cyan]Initializing MacScribe[/bold cyan]")
    console.print(f"Model: [green]{model}[/green]")
    console.print(f"Language: [green]{language or 'auto-detect'}[/green]")
    console.print(f"Output formats: [green]{', '.join(formats_list)}[/green]")
    console.print(f"Output directory: [green]{output}[/green]\n")

    transcriber = Transcriber(
        model_name=model,
        language=language,
        auto_update=not no_auto_update
    )

    # Process each file
    for input_file in input_files:
        try:
            console.print(f"[bold]Processing:[/bold] {input_file.name}")

            # Transcribe
            result = transcriber.transcribe_file(
                input_file,
                verbose=verbose
            )

            # Save in each requested format
            for format_name in formats_list:
                try:
                    formatter = get_formatter(format_name)

                    # Generate output filename
                    output_file = output / f"{input_file.stem}{formatter.extension}"

                    # Save formatted output
                    formatter.save(result, output_file)
                    console.print(
                        f"  [green]✓[/green] Saved as {format_name.upper()}: "
                        f"{output_file.name}"
                    )

                except Exception as e:
                    console.print(
                        f"  [red]✗[/red] Failed to save {format_name.upper()}: {e}"
                    )

            console.print()

        except Exception as e:
            console.print(f"[red]Error processing {input_file.name}: {e}[/red]\n")
            continue

    # Cleanup
    transcriber.cleanup()
    console.print("[green]✓ All files processed[/green]")


def main() -> None:
    """Entry point for CLI."""
    try:
        cli()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


if __name__ == '__main__':
    main()