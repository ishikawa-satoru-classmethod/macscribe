"""Tests for VAD implementations."""

from unittest.mock import patch

import numpy as np
import pytest

from macscribe.core.vad import (
    VAD,
    SileroVADOnnx,
    VolumeVAD,
    _to_float32_mono,
    make_vad,
)


def _sine(amplitude: float, length: int, freq: float = 440.0, sr: int = 16000) -> np.ndarray:
    """Generate a float32 sine wave of given amplitude."""
    t = np.arange(length, dtype=np.float32) / sr
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_to_float32_mono_int16_conversion() -> None:
    arr = np.array([0, 16384, -16384], dtype=np.int16)
    out = _to_float32_mono(arr)
    assert out.dtype == np.float32
    assert np.allclose(out, [0.0, 16384 / 32768.0, -16384 / 32768.0])


def test_to_float32_mono_float32_passthrough() -> None:
    arr = np.array([0.1, -0.2], dtype=np.float32)
    out = _to_float32_mono(arr)
    assert out.dtype == np.float32
    # Same buffer is acceptable; just check values.
    assert np.allclose(out, [0.1, -0.2])


def test_volume_vad_silence_is_not_speech() -> None:
    vad = VolumeVAD(threshold_db=-40.0)
    silence = np.zeros(480, dtype=np.float32)
    assert vad.is_speech(silence, 16000) is False


def test_volume_vad_loud_signal_is_speech() -> None:
    vad = VolumeVAD(threshold_db=-40.0)
    loud = _sine(amplitude=0.5, length=480)  # ~ -9 dBFS
    assert vad.is_speech(loud, 16000) is True


def test_volume_vad_quiet_signal_is_not_speech() -> None:
    vad = VolumeVAD(threshold_db=-40.0)
    quiet = _sine(amplitude=0.001, length=480)  # ~ -63 dBFS
    assert vad.is_speech(quiet, 16000) is False


def test_volume_vad_threshold_at_boundary() -> None:
    # 0.1 peak amplitude sine has RMS ≈ 0.0707 → ≈ -23 dBFS.
    sig = _sine(amplitude=0.1, length=480)
    assert VolumeVAD(threshold_db=-25.0).is_speech(sig, 16000) is True
    assert VolumeVAD(threshold_db=-20.0).is_speech(sig, 16000) is False


def test_volume_vad_empty_array() -> None:
    vad = VolumeVAD()
    empty = np.array([], dtype=np.float32)
    assert vad.is_speech(empty, 16000) is False


def test_volume_vad_int16_input_handled() -> None:
    vad = VolumeVAD(threshold_db=-40.0)
    # 16384 / 32768 = 0.5 amplitude sine
    f = _sine(0.5, 480)
    int16 = (f * 32768.0).astype(np.int16)
    assert vad.is_speech(int16, 16000) is True


def test_volume_vad_reset_is_noop() -> None:
    vad = VolumeVAD()
    vad.reset()  # should not raise


def test_volume_vad_implements_vad_protocol() -> None:
    assert isinstance(VolumeVAD(), VAD)


def test_make_vad_volume_returns_volume_vad() -> None:
    vad = make_vad("volume", volume_threshold_db=-30.0)
    assert isinstance(vad, VolumeVAD)
    assert vad.threshold_db == -30.0


def test_make_vad_silero_falls_back_on_failure() -> None:
    """When Silero init fails (e.g. offline), make_vad falls back to VolumeVAD."""
    with patch.object(
        SileroVADOnnx,
        "_download_default_model",
        side_effect=RuntimeError("no network"),
    ):
        vad = make_vad("silero_onnx", volume_threshold_db=-35.0)
    assert isinstance(vad, VolumeVAD)
    assert vad.threshold_db == -35.0


def test_make_vad_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="Unknown VAD kind"):
        make_vad("garbage")  # type: ignore[arg-type]


def test_silero_required_frame_size() -> None:
    assert SileroVADOnnx.required_frame_size(16000) == 512
    assert SileroVADOnnx.required_frame_size(8000) == 256
    with pytest.raises(ValueError, match="supports 8000/16000"):
        SileroVADOnnx.required_frame_size(44100)
