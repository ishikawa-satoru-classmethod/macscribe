"""JSON formatter for transcription output."""

import json
from typing import Dict
from .base import BaseFormatter


class JSONFormatter(BaseFormatter):
    """Formatter for JSON output."""

    @property
    def extension(self) -> str:
        """Get file extension."""
        return '.json'

    @property
    def name(self) -> str:
        """Get formatter name."""
        return 'JSON'

    def format(self, transcription_result: Dict) -> str:
        """Format transcription as JSON.

        Args:
            transcription_result: Transcription data dictionary.

        Returns:
            JSON formatted string.
        """
        # Create output structure
        output = {
            'text': transcription_result.get('text', ''),
            'segments': []
        }

        # Add segments with cleaned data
        segments = transcription_result.get('segments', [])
        for segment in segments:
            segment_data = {
                'start': segment.get('start', 0),
                'end': segment.get('end', 0),
                'text': segment.get('text', '').strip()
            }

            # Add optional fields if present
            if 'id' in segment:
                segment_data['id'] = segment['id']

            if 'temperature' in segment:
                segment_data['temperature'] = segment['temperature']

            if 'avg_logprob' in segment:
                segment_data['avg_logprob'] = segment['avg_logprob']

            if 'compression_ratio' in segment:
                segment_data['compression_ratio'] = segment['compression_ratio']

            if 'no_speech_prob' in segment:
                segment_data['no_speech_prob'] = segment['no_speech_prob']

            output['segments'].append(segment_data)

        # Add language if available
        if 'language' in transcription_result:
            output['language'] = transcription_result['language']

        # Add metadata if available
        if 'metadata' in transcription_result:
            output['metadata'] = transcription_result['metadata']

        # Convert to JSON string with indentation
        return json.dumps(output, indent=2, ensure_ascii=False)