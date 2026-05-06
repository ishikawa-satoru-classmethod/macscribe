"""Audio input device discovery shared between the Streamlit UI and CLI.

Kept tiny on purpose: ``sounddevice`` is imported lazily so the test suite
and non-realtime call paths don't pay for PortAudio initialization.
"""

from __future__ import annotations

from typing import List, Optional


def list_input_devices() -> List[str]:
    """Return microphone-capable device names. Empty list on failure."""
    try:
        import sounddevice as sd

        return [str(d["name"]) for d in sd.query_devices() if d["max_input_channels"] > 0]
    except Exception:
        return []


def pick_default_input_device() -> Optional[str]:
    """Prefer the built-in MacBook mic over Continuity / Bluetooth devices.

    Continuity Camera mics (iPhone/iPad) and AirPlay devices are often
    enumerated first by Core Audio on macOS, leading to surprising captures.
    """
    devices = list_input_devices()
    for name in devices:
        low = name.lower()
        if "macbook pro" in low or "macbook air" in low:
            return name
    for name in devices:
        if "macbook" in name.lower():
            return name
    return None


def get_system_default_input_name() -> Optional[str]:
    """Return the OS-default input device name, or None if unknown.

    Used by the UI to mark which entry in the device picker would be opened
    when the user leaves the selection on "system default".
    """
    try:
        import sounddevice as sd

        default = sd.default.device
        index = default[0] if isinstance(default, (tuple, list)) else default
        if index is None or (isinstance(index, int) and index < 0):
            return None
        info = sd.query_devices(index)
        if info.get("max_input_channels", 0) <= 0:
            return None
        name = info.get("name")
        return str(name) if name else None
    except Exception:
        return None
