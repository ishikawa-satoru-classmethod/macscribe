"""Audio extraction and processing module."""

import tempfile
from pathlib import Path
from typing import Optional, Union

import ffmpeg
from rich.console import Console

console = Console()


class AudioProcessor:
    """Handles audio extraction and conversion from video/audio files."""

    SUPPORTED_VIDEO_FORMATS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
    SUPPORTED_AUDIO_FORMATS = {'.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg', '.wma'}

    def __init__(self, temp_dir: Optional[Path] = None) -> None:
        """Initialize AudioProcessor.

        Args:
            temp_dir: Directory for temporary files. Uses system temp if None.
        """
        self.temp_dir = temp_dir or Path(tempfile.gettempdir())
        self.temp_dir = Path(self.temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def is_video_file(self, file_path: Path) -> bool:
        """Check if file is a supported video format.

        Args:
            file_path: Path to the file to check.

        Returns:
            True if the file is a supported video format.
        """
        return file_path.suffix.lower() in self.SUPPORTED_VIDEO_FORMATS

    def is_audio_file(self, file_path: Path) -> bool:
        """Check if file is a supported audio format.

        Args:
            file_path: Path to the file to check.

        Returns:
            True if the file is a supported audio format.
        """
        return file_path.suffix.lower() in self.SUPPORTED_AUDIO_FORMATS

    def is_supported_format(self, file_path: Path) -> bool:
        """Check if file format is supported.

        Args:
            file_path: Path to the file to check.

        Returns:
            True if the file format is supported.
        """
        return self.is_video_file(file_path) or self.is_audio_file(file_path)

    def extract_audio(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        sample_rate: int = 16000,
        mono: bool = True
    ) -> Path:
        """Extract and convert audio from video/audio file.

        Converts to Whisper-compatible format (16kHz, mono WAV).

        Args:
            input_path: Path to input video/audio file.
            output_path: Path for output audio file. Auto-generated if None.
            sample_rate: Target sample rate in Hz (default: 16000).
            mono: Convert to mono if True (default: True).

        Returns:
            Path to the extracted audio file.

        Raises:
            ValueError: If input file format is not supported.
            RuntimeError: If audio extraction fails.
        """
        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        if not self.is_supported_format(input_path):
            raise ValueError(
                f"Unsupported file format: {input_path.suffix}. "
                f"Supported video formats: {', '.join(self.SUPPORTED_VIDEO_FORMATS)}. "
                f"Supported audio formats: {', '.join(self.SUPPORTED_AUDIO_FORMATS)}"
            )

        # Generate output path if not provided
        if output_path is None:
            output_path = self.temp_dir / f"{input_path.stem}.wav"
        else:
            output_path = Path(output_path)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Build ffmpeg command
            stream = ffmpeg.input(str(input_path))

            # Audio processing options
            audio_opts = {
                'ar': sample_rate,  # Sample rate
                'acodec': 'pcm_s16le'  # 16-bit PCM
            }

            if mono:
                audio_opts['ac'] = 1  # Convert to mono

            # Apply audio options and output
            stream = ffmpeg.output(stream, str(output_path), **audio_opts)

            # Overwrite output file if it exists
            stream = ffmpeg.overwrite_output(stream)

            # Run the conversion
            console.print(f"[cyan]Extracting audio from {input_path.name}...[/cyan]")
            ffmpeg.run(stream, capture_stdout=True, capture_stderr=True, quiet=True)
            console.print(f"[green]✓ Audio extracted to {output_path.name}[/green]")

            return output_path

        except ffmpeg.Error as e:
            error_msg = e.stderr.decode() if e.stderr else str(e)
            raise RuntimeError(f"Failed to extract audio: {error_msg}")

    def get_audio_duration(self, file_path: Union[str, Path]) -> float:
        """Get duration of audio/video file in seconds.

        Args:
            file_path: Path to audio/video file.

        Returns:
            Duration in seconds.

        Raises:
            RuntimeError: If duration cannot be determined.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            probe = ffmpeg.probe(str(file_path))
            duration = float(probe['format']['duration'])
            return duration
        except (ffmpeg.Error, KeyError) as e:
            raise RuntimeError(f"Failed to get audio duration: {e}")

    def cleanup_temp_files(self) -> None:
        """Clean up temporary audio files."""
        if self.temp_dir.exists():
            for wav_file in self.temp_dir.glob("*.wav"):
                try:
                    wav_file.unlink()
                except Exception as e:
                    console.print(f"[yellow]Warning: Could not delete {wav_file}: {e}[/yellow]")