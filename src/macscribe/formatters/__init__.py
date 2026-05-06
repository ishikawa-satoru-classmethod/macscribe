"""Output formatters for transcription results."""

from typing import Dict, Type
from .base import BaseFormatter
from .text import TextFormatter
from .json_formatter import JSONFormatter
from .srt import SRTFormatter
from .vtt import VTTFormatter

# Available formatters (includes 'text' as alias for 'txt')
FORMATTERS: Dict[str, Type[BaseFormatter]] = {
    'txt': TextFormatter,
    'text': TextFormatter,
    'json': JSONFormatter,
    'srt': SRTFormatter,
    'vtt': VTTFormatter,
}

# Canonical format names (excludes aliases) — single source of truth for CLI / config / UI
VALID_FORMATS: frozenset = frozenset({'txt', 'json', 'srt', 'vtt'})


def get_formatter(format_name: str) -> BaseFormatter:
    """Get formatter instance by name.

    Args:
        format_name: Name of the format (txt, json, srt, vtt).

    Returns:
        Formatter instance.

    Raises:
        ValueError: If format is not supported.
    """
    format_name = format_name.lower()

    if format_name not in FORMATTERS:
        available = ', '.join(FORMATTERS.keys())
        raise ValueError(
            f"Unsupported format: {format_name}. "
            f"Available formats: {available}"
        )

    formatter_class = FORMATTERS[format_name]
    return formatter_class()


__all__ = [
    'BaseFormatter',
    'TextFormatter',
    'JSONFormatter',
    'SRTFormatter',
    'VTTFormatter',
    'FORMATTERS',
    'VALID_FORMATS',
    'get_formatter',
]