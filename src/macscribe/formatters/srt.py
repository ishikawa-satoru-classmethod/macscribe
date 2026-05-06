"""SRT subtitle formatter for transcription output."""

from typing import Dict, List
from .base import BaseFormatter


class SRTFormatter(BaseFormatter):
    """Formatter for SRT subtitle output."""

    @property
    def extension(self) -> str:
        """Get file extension."""
        return '.srt'

    @property
    def name(self) -> str:
        """Get formatter name."""
        return 'SRT'

    def format(self, transcription_result: Dict) -> str:
        """Format transcription as SRT subtitles.

        Args:
            transcription_result: Transcription data dictionary.

        Returns:
            SRT formatted string.
        """
        segments = transcription_result.get('segments', [])

        if not segments:
            return ""

        srt_lines = []

        for i, segment in enumerate(segments, 1):
            # Get segment data
            start_time = segment.get('start', 0)
            end_time = segment.get('end', 0)
            text = segment.get('text', '').strip()

            if not text:
                continue

            # Format as SRT
            # Line 1: Subtitle number
            srt_lines.append(str(i))

            # Line 2: Timestamps (format: HH:MM:SS,mmm --> HH:MM:SS,mmm)
            start_formatted = self.format_timestamp(start_time, include_milliseconds=True)
            end_formatted = self.format_timestamp(end_time, include_milliseconds=True)
            srt_lines.append(f"{start_formatted} --> {end_formatted}")

            # Line 3: Subtitle text (can be multiple lines)
            # Split long lines if needed
            text_lines = self._split_long_text(text)
            srt_lines.append('\n'.join(text_lines))

            # Line 4: Empty line between subtitles
            srt_lines.append('')

        # Join all lines
        return '\n'.join(srt_lines).strip()

    @staticmethod
    def _split_long_text(text: str, max_chars: int = 42) -> List[str]:
        """Split long text into multiple lines for better readability.

        Args:
            text: Text to split.
            max_chars: Maximum characters per line.

        Returns:
            List of text lines.
        """
        if len(text) <= max_chars:
            return [text]

        words = text.split()
        lines = []
        current_line = []
        current_length = 0

        for word in words:
            word_length = len(word)

            # Check if adding this word exceeds the limit
            if current_length + word_length + len(current_line) > max_chars:
                if current_line:
                    lines.append(' '.join(current_line))
                    current_line = [word]
                    current_length = word_length
                else:
                    # Word is longer than max_chars, add it as is
                    lines.append(word)
                    current_length = 0
            else:
                current_line.append(word)
                current_length += word_length

        # Add remaining words
        if current_line:
            lines.append(' '.join(current_line))

        # Limit to 2 lines for readability
        if len(lines) > 2:
            # Rejoin and split into exactly 2 lines
            full_text = ' '.join(lines)
            mid_point = len(full_text) // 2

            # Find the nearest space to the midpoint
            for i in range(mid_point, len(full_text)):
                if full_text[i] == ' ':
                    return [full_text[:i].strip(), full_text[i:].strip()]

            # If no space found, split at midpoint
            return [full_text[:mid_point].strip(), full_text[mid_point:].strip()]

        return lines