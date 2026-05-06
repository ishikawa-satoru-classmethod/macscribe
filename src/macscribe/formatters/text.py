"""Plain text formatter for transcription output."""

from typing import Dict
from .base import BaseFormatter


class TextFormatter(BaseFormatter):
    """Formatter for plain text output."""

    @property
    def extension(self) -> str:
        """Get file extension."""
        return '.txt'

    @property
    def name(self) -> str:
        """Get formatter name."""
        return 'Text'

    def format(self, transcription_result: Dict) -> str:
        """Format transcription as plain text.

        Args:
            transcription_result: Transcription data dictionary.

        Returns:
            Plain text transcription.
        """
        # Get the full text
        text = transcription_result.get('text', '')

        # Clean up the text
        text = text.strip()

        # Add metadata header if available
        metadata = transcription_result.get('metadata', {})
        if metadata:
            header_lines = []

            if 'original_filename' in metadata:
                header_lines.append(f"File: {metadata['original_filename']}")

            if 'language' in metadata:
                header_lines.append(f"Language: {metadata['language']}")

            if 'model' in metadata:
                header_lines.append(f"Model: {metadata['model']}")

            if 'duration' in metadata:
                duration = metadata['duration']
                header_lines.append(f"Duration: {self._format_duration(duration)}")

            if header_lines:
                header = '\n'.join(header_lines)
                separator = '-' * 60
                text = f"{header}\n{separator}\n\n{text}"

        return text

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration in seconds to readable string."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"