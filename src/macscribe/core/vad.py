"""Voice Activity Detection for streaming transcription.

Two implementations are provided:

- ``VolumeVAD``: RMS-based threshold detector. No model dependency.
- ``SileroVADOnnx``: Silero VAD running via ``onnxruntime`` (no PyTorch).

Both conform to the :class:`VAD` Protocol so the streaming pipeline can swap
implementations purely from configuration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Optional, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


@runtime_checkable
class VAD(Protocol):
    """Contract for a streaming voice-activity detector.

    Implementations classify a short PCM frame as speech or silence and may
    keep internal state across calls (e.g. RNN hidden state for Silero).
    """

    def is_speech(self, frame: np.ndarray, sample_rate: int) -> bool:
        """Return True if ``frame`` contains speech."""
        ...

    def reset(self) -> None:
        """Clear any internal state. Called between sessions."""
        ...


def _to_float32_mono(frame: np.ndarray) -> np.ndarray:
    """Coerce a frame into float32 in [-1.0, 1.0]."""
    if frame.dtype == np.int16:
        return frame.astype(np.float32) / 32768.0
    if frame.dtype != np.float32:
        return frame.astype(np.float32)
    return frame


class VolumeVAD:
    """RMS volume threshold based VAD.

    The threshold is expressed in dBFS (0 dB = full scale). A typical speech
    floor is around -40 dB; ambient quiet rooms tend to sit at -55 dB or below.
    """

    def __init__(self, threshold_db: float = -50.0) -> None:
        self.threshold_db = threshold_db

    def is_speech(self, frame: np.ndarray, sample_rate: int) -> bool:
        if frame.size == 0:
            return False
        f = _to_float32_mono(frame)
        rms = float(np.sqrt(np.mean(np.square(f))))
        if rms <= 1e-10:
            return False
        db = 20.0 * np.log10(rms)
        return bool(db >= self.threshold_db)

    def reset(self) -> None:
        return None


class SileroVADOnnx:
    """Silero VAD via ONNX Runtime.

    The model is fetched once via :func:`huggingface_hub.hf_hub_download` and
    cached locally. The Silero v5 ONNX model accepts:

    * ``input`` — float32 audio of length 512 (16 kHz) or 256 (8 kHz)
    * ``state`` — float32 array shape (2, 1, 128), starts as zeros
    * ``sr`` — int64 scalar sample rate

    and returns ``(prob, new_state)``.
    """

    SILERO_REPO = "onnx-community/silero-vad"
    SILERO_FILE = "onnx/model.onnx"
    _STATE_SHAPE = (2, 1, 128)

    def __init__(
        self,
        model_path: Optional[Path] = None,
        threshold: float = 0.5,
    ) -> None:
        import onnxruntime as ort  # lazy: only when this VAD is selected

        if model_path is None:
            model_path = self._download_default_model()
        self.threshold = threshold
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self._state: np.ndarray = np.zeros(self._STATE_SHAPE, dtype=np.float32)

    @staticmethod
    def _download_default_model() -> Path:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=SileroVADOnnx.SILERO_REPO,
            filename=SileroVADOnnx.SILERO_FILE,
        )
        return Path(cached)

    @staticmethod
    def required_frame_size(sample_rate: int) -> int:
        if sample_rate == 16000:
            return 512
        if sample_rate == 8000:
            return 256
        raise ValueError(f"Silero VAD supports 8000/16000 Hz only, got {sample_rate}")

    def is_speech(self, frame: np.ndarray, sample_rate: int) -> bool:
        expected = self.required_frame_size(sample_rate)
        f = _to_float32_mono(frame)
        if f.size != expected:
            if f.size > expected:
                f = f[:expected]
            else:
                f = np.pad(f, (0, expected - f.size))
        ort_inputs = {
            "input": f.reshape(1, expected).astype(np.float32),
            "state": self._state,
            "sr": np.array(sample_rate, dtype=np.int64),
        }
        prob, new_state = self._session.run(None, ort_inputs)
        self._state = new_state
        return bool(np.asarray(prob).item() >= self.threshold)

    def reset(self) -> None:
        self._state = np.zeros(self._STATE_SHAPE, dtype=np.float32)


def make_vad(
    kind: Literal["volume", "silero_onnx"],
    *,
    volume_threshold_db: float = -50.0,
    silero_threshold: float = 0.5,
    silero_model_path: Optional[Path] = None,
) -> VAD:
    """Build a VAD instance from configuration.

    Falls back to ``VolumeVAD`` if ``silero_onnx`` initialization fails
    (e.g. no network, model corrupt). The fallback is logged as a warning.
    """
    if kind == "volume":
        return VolumeVAD(threshold_db=volume_threshold_db)
    if kind == "silero_onnx":
        try:
            return SileroVADOnnx(
                model_path=silero_model_path,
                threshold=silero_threshold,
            )
        except Exception as exc:
            logger.warning(
                "Failed to initialize Silero VAD, falling back to VolumeVAD: %s",
                exc,
            )
            return VolumeVAD(threshold_db=volume_threshold_db)
    raise ValueError(f"Unknown VAD kind: {kind}")
