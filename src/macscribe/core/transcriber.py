"""Core transcription functionality."""

from pathlib import Path
from typing import Dict, List, Optional, Union

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .audio import AudioProcessor
from .models import ModelManager, DEFAULT_MODEL

console = Console()


class Transcriber:
    """Main transcription engine coordinating audio processing and model inference."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        language: Optional[str] = None,
        temp_dir: Optional[Path] = None,
        auto_update: bool = True
    ) -> None:
        """Initialize Transcriber.

        Args:
            model_name: Name of Whisper model to use.
            language: Language code for transcription. Auto-detect if None.
            temp_dir: Directory for temporary files.
            auto_update: Whether to automatically check and download model updates.
        """
        self.model_name = model_name
        self.language = language
        self.audio_processor = AudioProcessor(temp_dir=temp_dir)
        self.model_manager = ModelManager(auto_update=auto_update)

    def transcribe_file(
        self,
        input_path: Union[str, Path],
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        verbose: bool = False
    ) -> Dict:
        """Transcribe a single video or audio file.

        Args:
            input_path: Path to input file.
            model_name: Model to use. Uses instance default if None.
            language: Language code. Uses instance default if None.
            verbose: Show detailed progress if True.

        Returns:
            Transcription result dictionary with text, segments, and metadata.

        Raises:
            FileNotFoundError: If input file doesn't exist.
            ValueError: If file format is not supported.
            RuntimeError: If transcription fails.
        """
        input_path = Path(input_path)

        # Validate input file
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        if not self.audio_processor.is_supported_format(input_path):
            raise ValueError(f"Unsupported file format: {input_path.suffix}")

        # Use provided parameters or instance defaults
        model_name = model_name or self.model_name
        language = language or self.language

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                disable=not verbose
            ) as progress:

                # Extract audio if needed
                if self.audio_processor.is_video_file(input_path):
                    task = progress.add_task("Extracting audio...", total=None)
                    audio_path = self.audio_processor.extract_audio(input_path)
                    progress.update(task, completed=True)
                else:
                    # For audio files, convert to Whisper-compatible format
                    if input_path.suffix.lower() != '.wav':
                        task = progress.add_task("Converting audio format...", total=None)
                        audio_path = self.audio_processor.extract_audio(input_path)
                        progress.update(task, completed=True)
                    else:
                        audio_path = input_path

                # Get audio duration
                duration = self.audio_processor.get_audio_duration(audio_path)
                console.print(f"[cyan]Audio duration: {self._format_duration(duration)}[/cyan]")

                # Transcribe audio
                task = progress.add_task("Transcribing...", total=None)
                result = self.model_manager.transcribe(
                    str(audio_path),
                    model_name=model_name,
                    language=language
                )
                progress.update(task, completed=True)

            # Add metadata to result
            result['metadata'] = {
                'input_file': str(input_path),
                'model': model_name,
                'language': result.get('language', language),
                'duration': duration
            }

            # Clean up temporary files if created
            if audio_path != input_path:
                try:
                    audio_path.unlink()
                except Exception:
                    pass  # Ignore cleanup errors

            return result

        except Exception as e:
            raise RuntimeError(f"Transcription failed: {e}")

    def transcribe_batch(
        self,
        input_paths: List[Union[str, Path]],
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        verbose: bool = False
    ) -> List[Dict]:
        """Transcribe multiple files.

        Args:
            input_paths: List of paths to input files.
            model_name: Model to use. Uses instance default if None.
            language: Language code. Uses instance default if None.
            verbose: Show detailed progress if True.

        Returns:
            List of transcription results.
        """
        results = []
        total_files = len(input_paths)

        for i, input_path in enumerate(input_paths, 1):
            console.print(f"\n[bold cyan]Processing file {i}/{total_files}:[/bold cyan] {input_path}")

            try:
                result = self.transcribe_file(
                    input_path,
                    model_name=model_name,
                    language=language,
                    verbose=verbose
                )
                results.append(result)
                console.print(f"[green]✓ Successfully transcribed: {Path(input_path).name}[/green]")

            except Exception as e:
                console.print(f"[red]✗ Failed to transcribe {input_path}: {e}[/red]")
                results.append({
                    'error': str(e),
                    'metadata': {'input_file': str(input_path)}
                })

        return results

    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages.

        Returns:
            List of language codes.
        """
        # Common languages supported by Whisper
        return [
            'en', 'zh', 'de', 'es', 'ru', 'ko', 'fr', 'ja', 'pt', 'tr',
            'pl', 'ca', 'nl', 'ar', 'sv', 'it', 'id', 'hi', 'fi', 'vi',
            'he', 'uk', 'el', 'ms', 'cs', 'ro', 'da', 'hu', 'ta', 'no',
            'th', 'ur', 'hr', 'bg', 'lt', 'la', 'mi', 'ml', 'cy', 'sk',
            'te', 'fa', 'lv', 'bn', 'sr', 'az', 'sl', 'kn', 'et', 'mk',
            'br', 'eu', 'is', 'hy', 'ne', 'mn', 'bs', 'kk', 'sq', 'sw',
            'gl', 'mr', 'pa', 'si', 'km', 'sn', 'yo', 'so', 'af', 'oc',
            'ka', 'be', 'tg', 'sd', 'gu', 'am', 'yi', 'lo', 'uz', 'fo',
            'ht', 'ps', 'tk', 'nn', 'mt', 'sa', 'lb', 'my', 'bo', 'tl',
            'mg', 'as', 'tt', 'haw', 'ln', 'ha', 'ba', 'jw', 'su'
        ]

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration in seconds to human-readable string.

        Args:
            seconds: Duration in seconds.

        Returns:
            Formatted duration string (e.g., "1h 23m 45s").
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        parts = []
        if hours > 0:
            parts.append(f"{hours}h")
        if minutes > 0:
            parts.append(f"{minutes}m")
        parts.append(f"{secs}s")

        return " ".join(parts)

    def cleanup(self) -> None:
        """Clean up temporary files."""
        self.audio_processor.cleanup_temp_files()