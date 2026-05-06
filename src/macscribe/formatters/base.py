"""Base formatter class for transcription output."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Union


class BaseFormatter(ABC):
    """Abstract base class for output formatters."""

    def __init__(self) -> None:
        """Initialize BaseFormatter."""
        pass

    @property
    @abstractmethod
    def extension(self) -> str:
        """Get the file extension for this formatter.

        Returns:
            File extension including the dot (e.g., '.txt').
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Get the human-readable name of this formatter.

        Returns:
            Name of the formatter (e.g., 'Text').
        """
        pass

    @abstractmethod
    def format(self, transcription_result: Dict) -> str:
        """Format transcription result.

        Args:
            transcription_result: Dictionary containing transcription data.
                Expected keys:
                - 'text': Full transcribed text
                - 'segments': List of segment dictionaries with:
                    - 'start': Start time in seconds
                    - 'end': End time in seconds
                    - 'text': Segment text
                - 'language': Detected or specified language
                - 'metadata': Additional metadata

        Returns:
            Formatted string ready to be saved to file.
        """
        pass

    def save(
        self,
        transcription_result: Dict,
        output_path: Union[str, Path],
        encoding: str = 'utf-8'
    ) -> Path:
        """Save formatted transcription to file.

        Args:
            transcription_result: Dictionary containing transcription data.
            output_path: Path where the file should be saved.
            encoding: Text encoding to use.

        Returns:
            Path to the saved file.
        """
        output_path = Path(output_path)

        # Ensure the directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Format the content
        formatted_content = self.format(transcription_result)

        # Write to file
        output_path.write_text(formatted_content, encoding=encoding)

        return output_path

    @staticmethod
    def format_timestamp(seconds: float, include_milliseconds: bool = True) -> str:
        """Format seconds to timestamp string.

        Args:
            seconds: Time in seconds.
            include_milliseconds: Include milliseconds in output.

        Returns:
            Formatted timestamp (e.g., "00:01:23,456" or "00:01:23").
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60

        if include_milliseconds:
            whole_secs = int(secs)
            milliseconds = int((secs - whole_secs) * 1000)
            return f"{hours:02d}:{minutes:02d}:{whole_secs:02d},{milliseconds:03d}"
        else:
            return f"{hours:02d}:{minutes:02d}:{int(secs):02d}"