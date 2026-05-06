"""Real-time streaming transcription pipeline.

Wires three independent threads together via :class:`queue.Queue`:

1. :class:`StreamingAudioCapture` — pulls 30 ms PCM frames from the microphone
   using ``sounddevice`` and pushes them onto ``frame_queue``.
2. :class:`SpeechSegmenter` — runs a :class:`~macscribe.core.vad.VAD` over each
   frame, glues consecutive speech frames together (with hangover and a
   maximum cap) and emits float32 segments onto ``segment_queue``.
3. :class:`StreamingWorker` — sends each segment to MLX Whisper via
   :meth:`ModelManager.transcribe_array` and emits ``TranscriptResult`` rows
   onto ``result_queue``.

:class:`StreamingSession` ties the threads to a 6-state machine
(:class:`StreamingState`) and exposes ``start / pause / resume / stop`` for the
Streamlit UI. ``stop()`` is idempotent, so it can be invoked from rerun-driven
UI code or from cleanup paths without harm.
"""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, List, Literal, Optional

import numpy as np

from .models import DEFAULT_MODEL, ModelManager
from .vad import VAD, make_vad

logger = logging.getLogger(__name__)


SAMPLE_RATE_HZ = 16000
# Silero VAD v5 requires exactly 512 samples per inference at 16 kHz, so we
# use 32 ms blocks across the board. VolumeVAD doesn't care about the exact
# size, the segmenter math is in seconds, and worker / TranscriptBuffer are
# block-size agnostic — keeping a single block size simplifies everything.
FRAME_SAMPLES = 512
FRAME_DURATION_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE_HZ  # 32
INT16_PEAK = 32768.0

VadKind = Literal["volume", "silero_onnx"]

# Minimum RMS (in [0,1] float32 amplitude) for a *post-AGC* segment to be
# worth running through Whisper. Permissive (-66 dBFS) because the mic
# signal has already been auto-gained; we rely on hallucination filtering
# downstream rather than an aggressive RMS gate.
MIN_SEGMENT_RMS = 0.0005

# Decay factor applied to TranscriptBuffer.recent_peak each frame so the UI
# meter falls when the user goes quiet rather than latching at the peak.
PEAK_DECAY = 0.85

# Streamlit UI poll interval (ms) and CLI poll interval (s) shared across
# entry points so timing behaviour stays in sync.
UI_POLL_INTERVAL_MS = 1000
CLI_POLL_INTERVAL_S = 0.25

# Drop a Whisper output if the *exact* same text was emitted within this many
# seconds. Long enough to suppress hallucination loops on a quiet mic; short
# enough that genuine repeated phrases ("はい", "OK") still come through.
DEDUP_WINDOW_SEC = 10.0


def compute_rms(audio: np.ndarray) -> float:
    """RMS amplitude of a numpy buffer; 0.0 for empty input."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def amplitude_to_dbfs(linear: float, floor_db: float = -80.0) -> float:
    """Convert a [0, 1] linear amplitude to dBFS, clamped at ``floor_db``."""
    if linear <= 1e-10:
        return floor_db
    return float(20.0 * np.log10(linear))


def dbfs_to_meter_norm(db: float, floor_db: float = -60.0, ceil_db: float = 0.0) -> float:
    """Map a dBFS value to a [0, 1] meter fill ratio.

    Linear amplitude (peak/32768) is the wrong axis for a level meter — at
    -40 dBFS it's barely 1 % of full scale, even though the user is clearly
    speaking. Mapping decibels linearly to the bar gives a far more
    intuitive readout: -60 dB → empty, -30 dB → half, 0 dB → full.
    """
    if db <= floor_db:
        return 0.0
    if db >= ceil_db:
        return 1.0
    return (db - floor_db) / (ceil_db - floor_db)


# Whisper hallucination filler list. Limited to phrases that are *uniquely*
# YouTube/broadcast-subtitle artifacts (those containing 「ご視聴」「字幕」
# 「チャンネル登録」 etc). Generic short phrases like 「ありがとうございました」
# are NOT included here — Whisper might hallucinate those, but humans actually
# say them too, and dropping legitimate speech is worse than passing through
# the occasional filler.
_HALLUCINATION_PUNCT = "。、,.!！?？  \t\r\n"
_HALLUCINATIONS_JA = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご清聴ありがとうございました",
    "ご清聴ありがとうございます",
    "ご視聴いただきありがとうございました",
    "ご視聴いただきありがとうございます",
    "また次回お会いしましょう",
    "次回もよろしくお願いします",
    "チャンネル登録お願いします",
    "高評価とチャンネル登録お願いします",
    "字幕作成者",
    "字幕協力",
    "字幕by",
}
_HALLUCINATIONS_EN = {
    "thank you for watching",
    "thanks for watching",
    "thank you for watching.",
    "see you next time",
    "subscribe to my channel",
    "please subscribe",
}


def _is_hallucinated_filler(text: str) -> bool:
    """Heuristic: True if ``text`` looks like a Whisper hallucination."""
    s = text.strip().strip(_HALLUCINATION_PUNCT)
    if not s:
        return True
    if s in _HALLUCINATIONS_JA:
        return True
    return s.lower() in _HALLUCINATIONS_EN


# Auto-gain target peak in float32 amplitude. -3 dBFS leaves enough headroom
# to avoid hard clipping while pulling small MacBook mic signals up to a
# level Whisper's mel filterbank handles cleanly.
_AGC_TARGET_PEAK = 0.7
# Cap gain at +12 dB so pure noise (peak ≈ 0.05) does not get amplified into
# something the model decodes as fictional speech. +18 dB was too aggressive
# in practice and turned room hum into spurious "ありがとう" outputs.
_AGC_MAX_GAIN = 4.0


def preprocess_segment(audio: np.ndarray) -> np.ndarray:
    """Polish a 16 kHz mono float32 segment for Whisper.

    1. Subtract the DC offset that some mic preamps leave on the signal.
    2. Apply a soft auto-gain to bring quiet input up toward -3 dBFS.

    Designed to be cheap (no SciPy required) and stable on Apple Silicon.
    """
    if audio.size == 0:
        return audio
    out = audio.astype(np.float32, copy=True)
    out -= float(out.mean())
    peak = float(np.abs(out).max())
    if peak > 1e-6:
        gain = min(_AGC_TARGET_PEAK / peak, _AGC_MAX_GAIN)
        if gain > 1.0:
            out *= gain
    return out


class StreamingState(str, Enum):
    """Lifecycle states observed by both the worker threads and the UI."""

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass
class StreamingError:
    """Worker-thread error surfaced to the UI through ``error_queue``."""

    kind: str
    message: str


@dataclass
class TranscriptResult:
    """A single confirmed transcription segment."""

    start: float
    end: float
    text: str
    language: Optional[str] = None


@dataclass
class StreamingControl:
    """Shared state between worker threads and the Streamlit UI.

    Mutable objects (events, queues) are intentionally kept inside this
    dataclass so the entire bundle is held by a single ``st.session_state``
    key and survives Streamlit's per-interaction rerun.
    """

    stop_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    error_queue: "queue.Queue[StreamingError]" = field(
        default_factory=lambda: queue.Queue(maxsize=64)
    )
    frame_queue: "queue.Queue[np.ndarray]" = field(default_factory=lambda: queue.Queue(maxsize=200))
    segment_queue: "queue.Queue[np.ndarray]" = field(
        default_factory=lambda: queue.Queue(maxsize=20)
    )
    result_queue: "queue.Queue[TranscriptResult]" = field(
        default_factory=lambda: queue.Queue(maxsize=50)
    )


@dataclass
class StreamingConfig:
    """Tunable parameters for the streaming pipeline.

    Mirrors :class:`macscribe.config.StreamingConfig` but kept dependency-free
    in the core module so the pipeline can be unit-tested without pulling in
    pydantic.
    """

    model_name: str = DEFAULT_MODEL
    language: Optional[str] = None
    vad_kind: VadKind = "volume"
    volume_threshold_db: float = -50.0
    silero_threshold: float = 0.6
    min_segment_sec: float = 1.0
    silence_hangover_sec: float = 0.8
    max_segment_sec: float = 15.0
    padding_sec: float = 0.3
    input_device: Optional[str] = None


class TranscriptBuffer:
    """Holds confirmed transcription segments and the raw PCM audio.

    The raw audio is kept so the user can export the ongoing recording as a
    WAV file at any point — including while paused — without re-recording.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE_HZ) -> None:
        self.sample_rate = sample_rate
        self._segments: List[TranscriptResult] = []
        self._raw_pcm = bytearray()
        self._recent_peak: int = 0
        self._segments_detected: int = 0
        self._last_decode_info: str = ""
        self._frames_captured: int = 0
        self._zero_frame_run: int = 0
        self._lock = threading.Lock()

    def set_decode_info(self, info: str) -> None:
        with self._lock:
            self._last_decode_info = info

    @property
    def last_decode_info(self) -> str:
        with self._lock:
            return self._last_decode_info

    def append_segment(self, result: TranscriptResult) -> None:
        with self._lock:
            self._segments.append(result)

    def note_detected_segment(self) -> None:
        """Counter for segments emitted by the segmenter (pre-decode)."""
        with self._lock:
            self._segments_detected += 1

    @property
    def segments_detected(self) -> int:
        with self._lock:
            return self._segments_detected

    @property
    def recent_peak(self) -> int:
        with self._lock:
            return self._recent_peak

    @property
    def frames_captured(self) -> int:
        with self._lock:
            return self._frames_captured

    @property
    def zero_frame_run(self) -> int:
        with self._lock:
            return self._zero_frame_run

    def append_audio(self, pcm_float32: np.ndarray) -> None:
        """Append a float32 frame in [-1, 1] (the only path we capture in)."""
        cur_peak_norm = float(np.abs(pcm_float32).max()) if pcm_float32.size else 0.0
        int16 = np.clip(pcm_float32 * INT16_PEAK, -INT16_PEAK, INT16_PEAK - 1).astype(np.int16)
        with self._lock:
            self._raw_pcm.extend(int16.tobytes())
            cur_peak_int = int(cur_peak_norm * INT16_PEAK)
            self._recent_peak = max(cur_peak_int, int(self._recent_peak * PEAK_DECAY))
            self._frames_captured += 1
            # Track consecutive near-silent frames so the UI can flag a likely
            # OS-level mic mute / 0% input volume condition.
            if cur_peak_norm < 1e-4:
                self._zero_frame_run += 1
            else:
                self._zero_frame_run = 0

    def segments(self) -> List[TranscriptResult]:
        with self._lock:
            return list(self._segments)

    def as_text(self) -> str:
        with self._lock:
            return "\n".join(s.text for s in self._segments if s.text)

    def to_result_dict(self) -> dict:
        """Serialize for use with :mod:`macscribe.formatters`."""
        with self._lock:
            return {
                "text": "\n".join(s.text for s in self._segments if s.text),
                "language": self._segments[-1].language if self._segments else None,
                "segments": [
                    {"start": s.start, "end": s.end, "text": s.text} for s in self._segments
                ],
            }

    def to_wav_bytes(self) -> bytes:
        """Render the captured audio as an in-memory 16-bit mono WAV blob."""
        with self._lock:
            pcm = bytes(self._raw_pcm)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm)
        return buf.getvalue()

    def reset(self) -> None:
        with self._lock:
            self._segments.clear()
            self._raw_pcm.clear()
            self._recent_peak = 0
            self._segments_detected = 0
            self._last_decode_info = ""
            self._frames_captured = 0
            self._zero_frame_run = 0

    def has_audio(self) -> bool:
        with self._lock:
            return len(self._raw_pcm) > 0


class StreamingAudioCapture:
    """Thin wrapper around :class:`sounddevice.InputStream`.

    Captured frames are pushed both onto ``frame_queue`` (for the segmenter)
    and into ``transcript.append_audio`` so the user can export the running
    recording at any time. Callbacks must be lightweight: heavy work is done
    by the segmenter and worker threads.
    """

    def __init__(
        self,
        control: StreamingControl,
        transcript: TranscriptBuffer,
        config: StreamingConfig,
    ) -> None:
        self._control = control
        self._transcript = transcript
        self._config = config
        self._stream: Any = None  # sounddevice.InputStream when running

    def start(self) -> None:
        import sounddevice as sd  # lazy: keeps unit tests import-safe

        # Guard against a leaked InputStream from a previous start() — Streamlit
        # rerun races can re-enter without going through StreamingSession.stop.
        if self._stream is not None:
            self.stop()

        def _callback(indata, _frames, _time, status):  # type: ignore[no-untyped-def]
            if status:
                logger.debug("audio capture status flag: %s", status)
            if self._control.pause_event.is_set():
                return
            # `indata` is shape (frames, 1) float32 because we configure
            # channels=1 below; collapse to 1-D and copy because PortAudio
            # reuses the buffer after this callback returns.
            mono = indata[:, 0].copy()
            self._transcript.append_audio(mono)
            try:
                self._control.frame_queue.put_nowait(mono)
            except queue.Full:
                # UI fell behind; drop this frame rather than blocking the
                # PortAudio callback (which would distort or stop capture).
                logger.warning("frame_queue full — dropping frame")

        # MacBook built-in mics produce a fairly low-amplitude signal, so we
        # take the audio as float32 directly to avoid the int16 round-trip
        # quantization loss. latency='low' pairs well with our 30 ms blocks
        # on Core Audio.
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE_HZ,
            blocksize=FRAME_SAMPLES,
            dtype="float32",
            channels=1,
            device=self._config.input_device,
            callback=_callback,
            latency="low",
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.warning("error closing audio stream: %s", exc)
            finally:
                self._stream = None


class SpeechSegmenter(threading.Thread):
    """Group VAD-positive frames into bounded segments.

    Speech frames are buffered until either ``silence_hangover_sec`` of silence
    is observed or ``max_segment_sec`` is reached. The resulting buffer (with
    pre/post padding from ``padding_sec``) is forwarded as a 1-D float32 numpy
    array.
    """

    def __init__(
        self,
        control: StreamingControl,
        config: StreamingConfig,
        vad: VAD,
    ) -> None:
        super().__init__(name="macscribe-segmenter", daemon=True)
        self._control = control
        self._config = config
        self._vad = vad
        # Convert seconds → number of FRAME_SAMPLES-sized frames
        self._hangover_frames = int(config.silence_hangover_sec * 1000 / FRAME_DURATION_MS)
        self._max_frames = int(config.max_segment_sec * 1000 / FRAME_DURATION_MS)
        self._min_frames = int(config.min_segment_sec * 1000 / FRAME_DURATION_MS)
        self._padding_frames = int(config.padding_sec * 1000 / FRAME_DURATION_MS)

    def run(self) -> None:  # noqa: C901 - linear state machine, easier inline
        active: List[np.ndarray] = []
        pre_buffer: List[np.ndarray] = []
        silent_run = 0
        try:
            while not self._control.stop_event.is_set():
                try:
                    frame = self._control.frame_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if self._control.pause_event.is_set():
                    active.clear()
                    pre_buffer.clear()
                    silent_run = 0
                    self._vad.reset()
                    continue

                is_speech = self._vad.is_speech(frame, SAMPLE_RATE_HZ)
                if not active:
                    if is_speech:
                        # Open a new segment with the cached pre-roll silence
                        # so the very first phoneme is not clipped.
                        active.extend(pre_buffer)
                        active.append(frame)
                        pre_buffer.clear()
                        silent_run = 0
                    elif self._padding_frames > 0:
                        pre_buffer.append(frame)
                        if len(pre_buffer) > self._padding_frames:
                            pre_buffer.pop(0)
                else:
                    active.append(frame)
                    if is_speech:
                        silent_run = 0
                    else:
                        silent_run += 1

                    flush = silent_run >= self._hangover_frames or len(active) >= self._max_frames
                    if flush:
                        self._emit(active)
                        active = []
                        pre_buffer.clear()
                        silent_run = 0
                        self._vad.reset()
        except Exception as exc:
            logger.exception("segmenter crashed: %s", exc)
            try:
                self._control.error_queue.put_nowait(
                    StreamingError(kind="segmenter", message=str(exc))
                )
            except queue.Full:
                pass

    def _emit(self, frames: List[np.ndarray]) -> None:
        if len(frames) < self._min_frames:
            return
        # Capture path is exclusively float32 in [-1, 1]; tests sometimes pass
        # int16 frames so we still scale those, but production code never
        # takes the int16 branch.
        concatenated = np.concatenate(frames)
        if concatenated.dtype == np.int16:
            merged = concatenated.astype(np.float32) / INT16_PEAK
        else:
            merged = concatenated.astype(np.float32, copy=False)
        try:
            self._control.segment_queue.put(merged, timeout=2.0)
        except queue.Full:
            logger.warning("segment_queue full — dropping segment")


class StreamingWorker(threading.Thread):
    """Run MLX Whisper on each segment from ``segment_queue``."""

    def __init__(
        self,
        control: StreamingControl,
        config: StreamingConfig,
        model_manager: ModelManager,
        transcript: TranscriptBuffer,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name="macscribe-worker", daemon=True)
        self._control = control
        self._config = config
        self._models = model_manager
        self._transcript = transcript
        self._clock: Callable[[], float] = clock
        self._t0: Optional[float] = None
        # Time-windowed dedup: Whisper hallucinates the *same* phrase for
        # every near-silent segment, but legitimate repetition (e.g. "はい"
        # said multiple times in a meeting) is also normal. Track the last
        # ~20 outputs with timestamps and only suppress when the same text
        # already appeared within DEDUP_WINDOW_SEC. This keeps spam-killing
        # while letting genuine repeats through.
        self._recent_texts: deque[tuple[float, str]] = deque(maxlen=20)

    def run(self) -> None:
        try:
            while not self._control.stop_event.is_set():
                try:
                    segment = self._control.segment_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                self._handle_segment(segment)
        except Exception as exc:
            logger.exception("worker crashed: %s", exc)
            try:
                self._control.error_queue.put_nowait(
                    StreamingError(kind="worker", message=str(exc))
                )
            except queue.Full:
                pass

    def _handle_segment(self, audio: np.ndarray) -> None:
        if self._t0 is None:
            self._t0 = self._clock()
        start = self._clock() - self._t0
        self._transcript.note_detected_segment()

        # Apply AGC FIRST. The RMS gate after this point judges the polished
        # waveform, not the raw mic signal — otherwise quiet MacBook mics
        # routinely trip the silence threshold even when a human can hear
        # speech in the recording.
        polished = preprocess_segment(audio)
        polished_rms = compute_rms(polished)
        polished_peak = float(np.abs(polished).max()) if polished.size else 0.0
        if polished_rms < MIN_SEGMENT_RMS:
            msg = f"skipped: rms={polished_rms:.4f} < {MIN_SEGMENT_RMS} (silence)"
            logger.info(msg)
            self._transcript.set_decode_info(msg)
            return

        dur = polished.size / SAMPLE_RATE_HZ
        logger.info("transcribing: dur=%.2fs rms=%.3f peak=%.3f", dur, polished_rms, polished_peak)

        try:
            result = self._models.transcribe_array(
                polished,
                model_name=self._config.model_name,
                language=self._config.language,
                condition_on_previous_text=False,
                hallucination_silence_threshold=0.5,
            )
        except Exception as exc:
            logger.warning("transcription error: %s", exc)
            self._transcript.set_decode_info(f"error: {exc}")
            try:
                self._control.error_queue.put_nowait(
                    StreamingError(kind="transcribe", message=str(exc))
                )
            except queue.Full:
                pass
            return

        end = start + dur
        raw_text = result.get("text") or ""
        text = raw_text.strip()
        lang = result.get("language") or "?"
        logger.info("whisper out: lang=%s text=%r", lang, text[:120])

        if not text:
            self._transcript.set_decode_info(
                f"empty result (dur={dur:.1f}s rms={polished_rms:.3f} lang={lang})"
            )
            return
        if _is_hallucinated_filler(text):
            self._transcript.set_decode_info(f"filtered as filler: {text!r}")
            return
        # Time-windowed dedup. Drop only if the same text re-occurs *within*
        # DEDUP_WINDOW_SEC; legitimate repeats outside the window pass.
        now = self._clock()
        recent_match = any(
            t == text and (now - ts) < DEDUP_WINDOW_SEC for ts, t in self._recent_texts
        )
        if recent_match:
            self._transcript.set_decode_info(f"filtered as repeated: {text!r}")
            return

        self._recent_texts.append((now, text))
        self._transcript.set_decode_info(f"ok ({lang}): {text[:60]!r}")
        tr = TranscriptResult(
            start=start,
            end=end,
            text=text,
            language=result.get("language"),
        )
        self._transcript.append_segment(tr)
        try:
            self._control.result_queue.put_nowait(tr)
        except queue.Full:
            logger.warning("result_queue full — UI behind?")


class StreamingSession:
    """Orchestrates the three worker threads and exposes a 4-button API.

    Lifecycle (button → state):

        STOPPED  --start-->  STARTING -> RUNNING
        RUNNING  --pause-->  PAUSED
        PAUSED   --resume--> RUNNING
        RUNNING  --stop-->   STOPPING -> STOPPED
        PAUSED   --stop-->   STOPPING -> STOPPED
        *        --error-->  ERROR    -> (Stop resets to STOPPED)
    """

    def __init__(
        self,
        config: StreamingConfig,
        model_manager: Optional[ModelManager] = None,
        capture_factory: Optional[
            Callable[[StreamingControl, TranscriptBuffer, StreamingConfig], StreamingAudioCapture]
        ] = None,
        vad_factory: Optional[Callable[[StreamingConfig], VAD]] = None,
    ) -> None:
        self._config = config
        self._models = model_manager or ModelManager(auto_update=False)
        self._capture_factory = capture_factory or StreamingAudioCapture
        self._vad_factory = vad_factory or self._default_vad_factory
        self._lock = threading.Lock()
        self._state = StreamingState.STOPPED
        self.transcript = TranscriptBuffer()
        self.control = StreamingControl()
        self._capture: Optional[StreamingAudioCapture] = None
        self._segmenter: Optional[SpeechSegmenter] = None
        self._worker: Optional[StreamingWorker] = None

    @staticmethod
    def _default_vad_factory(config: StreamingConfig) -> VAD:
        return make_vad(
            config.vad_kind,  # type: ignore[arg-type]
            volume_threshold_db=config.volume_threshold_db,
            silero_threshold=config.silero_threshold,
        )

    @property
    def state(self) -> StreamingState:
        with self._lock:
            return self._state

    @property
    def config(self) -> StreamingConfig:
        return self._config

    def update_config(self, config: StreamingConfig) -> None:
        """Replace the config; only takes effect on the next ``start()``."""
        self._config = config

    def start(self) -> None:
        with self._lock:
            if self._state in (StreamingState.RUNNING, StreamingState.STARTING):
                return
            self._state = StreamingState.STARTING

        self.transcript.reset()
        self.control = StreamingControl()
        try:
            vad = self._vad_factory(self._config)
            self._segmenter = SpeechSegmenter(self.control, self._config, vad)
            self._worker = StreamingWorker(
                self.control, self._config, self._models, self.transcript
            )
            self._capture = self._capture_factory(self.control, self.transcript, self._config)
            self._segmenter.start()
            self._worker.start()
            self._capture.start()
        except Exception as exc:
            logger.exception("failed to start streaming session: %s", exc)
            self.control.stop_event.set()
            try:
                self.control.error_queue.put_nowait(StreamingError(kind="start", message=str(exc)))
            except queue.Full:
                pass
            with self._lock:
                self._state = StreamingState.ERROR
            return

        with self._lock:
            self._state = StreamingState.RUNNING

    def pause(self) -> None:
        with self._lock:
            if self._state != StreamingState.RUNNING:
                return
            self._state = StreamingState.PAUSED
        self.control.pause_event.set()
        if self._capture is not None:
            self._capture.stop()
            self._capture = None

    def resume(self) -> None:
        with self._lock:
            if self._state != StreamingState.PAUSED:
                return
            self._state = StreamingState.STARTING
        self.control.pause_event.clear()
        try:
            self._capture = self._capture_factory(self.control, self.transcript, self._config)
            self._capture.start()
        except Exception as exc:
            logger.exception("failed to resume streaming session: %s", exc)
            try:
                self.control.error_queue.put_nowait(StreamingError(kind="resume", message=str(exc)))
            except queue.Full:
                pass
            with self._lock:
                self._state = StreamingState.ERROR
            return
        with self._lock:
            self._state = StreamingState.RUNNING

    def stop(self) -> None:
        """Stop all workers. Idempotent — safe to call multiple times."""
        with self._lock:
            if self._state == StreamingState.STOPPED:
                return
            self._state = StreamingState.STOPPING
        self.control.stop_event.set()
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        for thr in (self._segmenter, self._worker):
            if thr is not None:
                thr.join(timeout=3.0)
        self._segmenter = None
        self._worker = None
        with self._lock:
            self._state = StreamingState.STOPPED

    def drain_results(self) -> List[TranscriptResult]:
        """Pop everything from ``result_queue`` for UI rendering."""
        out: List[TranscriptResult] = []
        try:
            while True:
                out.append(self.control.result_queue.get_nowait())
        except queue.Empty:
            pass
        return out

    def drain_errors(self) -> List[StreamingError]:
        out: List[StreamingError] = []
        try:
            while True:
                out.append(self.control.error_queue.get_nowait())
        except queue.Empty:
            pass
        return out
