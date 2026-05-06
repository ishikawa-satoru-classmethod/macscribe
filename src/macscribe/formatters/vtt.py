"""WebVTT subtitle formatter for transcription output."""

from typing import Dict
from .base import BaseFormatter


class VTTFormatter(BaseFormatter):
    """Formatter for WebVTT subtitle output."""

    @property
    def extension(self) -> str:
        """Get file extension."""
        return '.vtt'

    @property
    def name(self) -> str:
        """Get formatter name."""
        return 'VTT'

    def format(self, transcription_result: Dict) -> str:
        """Format transcription as WebVTT subtitles.

        Args:
            transcription_result: Transcription data dictionary.

        Returns:
            WebVTT formatted string.
        """
        segments = transcription_result.get('segments', [])

        # Start with WebVTT header
        vtt_lines = ['WEBVTT', '']

        # Add metadata as NOTE if available
        metadata = transcription_result.get('metadata', {})
        if metadata:
            vtt_lines.append('NOTE')
            if 'original_filename' in metadata:
                vtt_lines.append(f"File: {metadata['original_filename']}")
            if 'language' in metadata:
                vtt_lines.append(f"Language: {metadata['language']}")
            if 'model' in metadata:
                vtt_lines.append(f"Model: {metadata['model']}")
            vtt_lines.append('')

        # Add segments
        for i, segment in enumerate(segments, 1):
            # Get segment data
            start_time = segment.get('start', 0)
            end_time = segment.get('end', 0)
            text = segment.get('text', '').strip()

            if not text:
                continue

            # Optional: Add cue identifier
            vtt_lines.append(str(i))

            # Add timestamps (format: HH:MM:SS.mmm --> HH:MM:SS.mmm)
            start_formatted = self._format_vtt_timestamp(start_time)
            end_formatted = self._format_vtt_timestamp(end_time)
            vtt_lines.append(f"{start_formatted} --> {end_formatted}")

            # Add text (can be multiple lines)
            vtt_lines.append(text)

            # Empty line between cues
            vtt_lines.append('')

        # Join all lines
        return '\n'.join(vtt_lines).strip()

    @staticmethod
    def _format_vtt_timestamp(seconds: float) -> str:
        """Format seconds to WebVTT timestamp.

        WebVTT uses dots for milliseconds instead of commas.

        Args:
            seconds: Time in seconds.

        Returns:
            Formatted timestamp (e.g., "00:01:23.456").
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        whole_secs = int(secs)
        milliseconds = int((secs - whole_secs) * 1000)

        return f"{hours:02d}:{minutes:02d}:{whole_secs:02d}.{milliseconds:03d}"