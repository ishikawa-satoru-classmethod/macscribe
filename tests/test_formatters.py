"""Tests for output formatters."""

import json
import pytest

from macscribe.formatters import (
    TextFormatter,
    JSONFormatter,
    SRTFormatter,
    VTTFormatter,
    get_formatter
)


@pytest.fixture
def sample_transcription():
    """Sample transcription result for testing."""
    return {
        'text': 'Hello world. This is a test transcription.',
        'language': 'en',
        'segments': [
            {
                'id': 0,
                'start': 0.0,
                'end': 2.5,
                'text': 'Hello world.'
            },
            {
                'id': 1,
                'start': 2.5,
                'end': 5.0,
                'text': 'This is a test transcription.'
            }
        ],
        'metadata': {
            'original_filename': 'test.mp4',
            'model': 'small',
            'language': 'en',
            'duration': 5.0
        }
    }


def test_text_formatter(sample_transcription):
    """Test TextFormatter."""
    formatter = TextFormatter()

    assert formatter.extension == '.txt'
    assert formatter.name == 'Text'

    output = formatter.format(sample_transcription)

    assert 'Hello world. This is a test transcription.' in output
    assert 'File: test.mp4' in output
    assert 'Language: en' in output
    assert 'Model: small' in output


def test_json_formatter(sample_transcription):
    """Test JSONFormatter."""
    formatter = JSONFormatter()

    assert formatter.extension == '.json'
    assert formatter.name == 'JSON'

    output = formatter.format(sample_transcription)
    parsed = json.loads(output)

    assert parsed['text'] == 'Hello world. This is a test transcription.'
    assert len(parsed['segments']) == 2
    assert parsed['segments'][0]['text'] == 'Hello world.'
    assert parsed['language'] == 'en'
    assert 'metadata' in parsed


def test_srt_formatter(sample_transcription):
    """Test SRTFormatter."""
    formatter = SRTFormatter()

    assert formatter.extension == '.srt'
    assert formatter.name == 'SRT'

    output = formatter.format(sample_transcription)
    lines = output.split('\n')

    # Check SRT format structure
    assert lines[0] == '1'  # First subtitle number
    assert '-->' in lines[1]  # Timestamp line
    assert lines[2] == 'Hello world.'  # First subtitle text
    assert lines[4] == '2'  # Second subtitle number


def test_vtt_formatter(sample_transcription):
    """Test VTTFormatter."""
    formatter = VTTFormatter()

    assert formatter.extension == '.vtt'
    assert formatter.name == 'VTT'

    output = formatter.format(sample_transcription)
    lines = output.split('\n')

    # Check WebVTT format
    assert lines[0] == 'WEBVTT'
    assert 'NOTE' in output  # Metadata section
    assert '-->' in output  # Timestamps
    assert 'Hello world.' in output
    assert 'This is a test transcription.' in output


def test_get_formatter():
    """Test get_formatter function."""
    # Valid formatters
    assert isinstance(get_formatter('txt'), TextFormatter)
    assert isinstance(get_formatter('text'), TextFormatter)
    assert isinstance(get_formatter('json'), JSONFormatter)
    assert isinstance(get_formatter('srt'), SRTFormatter)
    assert isinstance(get_formatter('vtt'), VTTFormatter)

    # Case insensitive
    assert isinstance(get_formatter('TXT'), TextFormatter)
    assert isinstance(get_formatter('JSON'), JSONFormatter)

    # Invalid formatter
    with pytest.raises(ValueError):
        get_formatter('invalid')


def test_timestamp_formatting():
    """Test timestamp formatting methods."""
    from macscribe.formatters.base import BaseFormatter

    # Test with milliseconds
    timestamp = BaseFormatter.format_timestamp(65.456, include_milliseconds=True)
    assert timestamp == '00:01:05,456'

    # Test without milliseconds
    timestamp = BaseFormatter.format_timestamp(65.456, include_milliseconds=False)
    assert timestamp == '00:01:05'

    # Test with hours
    timestamp = BaseFormatter.format_timestamp(3665.123, include_milliseconds=True)
    assert timestamp == '01:01:05,123'