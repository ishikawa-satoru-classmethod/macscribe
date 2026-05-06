"""Tests for the streaming transcription pipeline."""

from __future__ import annotations

import io
import queue
import time
import wave

import numpy as np

from macscribe.core.streaming import (
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    SpeechSegmenter,
    StreamingAudioCapture,
    StreamingConfig,
    StreamingControl,
    StreamingSession,
    StreamingState,
    StreamingWorker,
    TranscriptBuffer,
    TranscriptResult,
)


def _frame_int16(value: int = 0) -> np.ndarray:
    """Build one FRAME_SAMPLES-long int16 frame at a constant amplitude."""
    return np.full(FRAME_SAMPLES, value, dtype=np.int16)


# ---------------------------------------------------------------------------
# TranscriptBuffer
# ---------------------------------------------------------------------------


def test_transcript_buffer_append_and_text() -> None:
    buf = TranscriptBuffer()
    buf.append_segment(TranscriptResult(0.0, 1.0, "hello"))
    buf.append_segment(TranscriptResult(1.0, 2.0, "world"))
    assert buf.as_text() == "hello\nworld"
    assert len(buf.segments()) == 2


def test_transcript_buffer_skips_empty_text_in_join() -> None:
    buf = TranscriptBuffer()
    buf.append_segment(TranscriptResult(0.0, 1.0, "ok"))
    buf.append_segment(TranscriptResult(1.0, 2.0, ""))
    assert buf.as_text() == "ok"


def test_transcript_buffer_to_result_dict_shape() -> None:
    buf = TranscriptBuffer()
    buf.append_segment(TranscriptResult(0.0, 1.0, "hi", language="en"))
    d = buf.to_result_dict()
    assert d["text"] == "hi"
    assert d["language"] == "en"
    assert d["segments"] == [{"start": 0.0, "end": 1.0, "text": "hi"}]


def test_transcript_buffer_to_wav_bytes_is_valid_wav() -> None:
    buf = TranscriptBuffer(sample_rate=SAMPLE_RATE_HZ)
    buf.append_audio(_frame_int16(1000))
    buf.append_audio(_frame_int16(-1000))
    blob = buf.to_wav_bytes()
    assert blob[:4] == b"RIFF"
    assert blob[8:12] == b"WAVE"
    with wave.open(io.BytesIO(blob), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == SAMPLE_RATE_HZ
        assert w.getnframes() == 2 * FRAME_SAMPLES


def test_transcript_buffer_reset_clears_audio_and_segments() -> None:
    buf = TranscriptBuffer()
    buf.append_segment(TranscriptResult(0.0, 1.0, "x"))
    buf.append_audio(_frame_int16(1000))
    assert buf.has_audio() is True
    buf.reset()
    assert buf.has_audio() is False
    assert buf.segments() == []
    assert buf.frames_captured == 0
    assert buf.zero_frame_run == 0


def test_transcript_buffer_frames_and_zero_run_counters() -> None:
    """The capture-side counters power the 'mic muted' UI warning."""
    buf = TranscriptBuffer()
    silent = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    loud = np.full(FRAME_SAMPLES, 0.3, dtype=np.float32)

    buf.append_audio(silent)
    buf.append_audio(silent)
    assert buf.frames_captured == 2
    assert buf.zero_frame_run == 2

    buf.append_audio(loud)
    assert buf.frames_captured == 3
    assert buf.zero_frame_run == 0  # reset by non-silent frame

    buf.append_audio(silent)
    assert buf.zero_frame_run == 1


# ---------------------------------------------------------------------------
# SpeechSegmenter
# ---------------------------------------------------------------------------


class _ScriptedVAD:
    """VAD whose decisions are scripted by a queue of booleans."""

    def __init__(self, script: list[bool]) -> None:
        self.script = list(script)
        self.calls = 0

    def is_speech(self, frame: np.ndarray, sample_rate: int) -> bool:
        self.calls += 1
        if not self.script:
            return False
        return self.script.pop(0)

    def reset(self) -> None:
        return None


def _drive_segmenter(
    vad_script: list[bool],
    config: StreamingConfig,
) -> list[np.ndarray]:
    """Push frames into the segmenter and collect emitted segments."""
    control = StreamingControl()
    vad = _ScriptedVAD(vad_script)
    seg = SpeechSegmenter(control, config, vad)
    seg.start()

    for _ in vad_script:
        control.frame_queue.put(_frame_int16(1000))

    # Wait until the segmenter has fully consumed the queued frames…
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not control.frame_queue.empty():
        time.sleep(0.02)
    # …and let any pending flush settle onto the segment_queue.
    time.sleep(0.3)

    out: list[np.ndarray] = []
    while True:
        try:
            out.append(control.segment_queue.get_nowait())
        except queue.Empty:
            break

    control.stop_event.set()
    seg.join(timeout=2.0)
    return out


def test_segmenter_emits_after_silence_hangover() -> None:
    config = StreamingConfig(
        min_segment_sec=0.06,  # 2 frames
        silence_hangover_sec=0.06,  # 2 frames
        max_segment_sec=10.0,
        padding_sec=0.0,
    )
    # 5 speech frames, then 3 silent frames → one segment expected.
    script = [True, True, True, True, True, False, False, False]
    segments = _drive_segmenter(script, config)
    assert len(segments) == 1
    # Speech length is 5 frames of speech + 2 trailing silence frames before flush.
    expected_min = 5 * FRAME_SAMPLES
    assert segments[0].size >= expected_min


def test_segmenter_drops_too_short_segments() -> None:
    config = StreamingConfig(
        min_segment_sec=0.18,  # 6 frames minimum
        silence_hangover_sec=0.06,  # 2 frames
        max_segment_sec=10.0,
        padding_sec=0.0,
    )
    # Only 2 speech frames followed by silence → below 6-frame minimum.
    script = [True, True, False, False, False]
    segments = _drive_segmenter(script, config)
    assert segments == []


def test_segmenter_flushes_at_max_segment() -> None:
    from macscribe.core.streaming import FRAME_DURATION_MS

    six_frames_sec = 6 * FRAME_DURATION_MS / 1000.0
    config = StreamingConfig(
        min_segment_sec=0.0,
        silence_hangover_sec=10.0,  # huge — would never flush on silence
        max_segment_sec=six_frames_sec,
        padding_sec=0.0,
    )
    # 8 speech frames, no silence → must flush at frame 6 due to max.
    script = [True] * 8
    segments = _drive_segmenter(script, config)
    assert len(segments) >= 1
    assert segments[0].size >= 6 * FRAME_SAMPLES
    assert segments[0].size <= 7 * FRAME_SAMPLES


# ---------------------------------------------------------------------------
# StreamingSession state transitions
# ---------------------------------------------------------------------------


class _FakeCapture:
    """Capture stub that records start/stop calls."""

    def __init__(
        self,
        control: StreamingControl,
        transcript: TranscriptBuffer,
        config: StreamingConfig,
    ) -> None:
        self.control = control
        self.transcript = transcript
        self.config = config
        self.started = 0
        self.stopped = 0

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1


def _make_session(
    config: StreamingConfig | None = None,
) -> tuple[StreamingSession, list[_FakeCapture]]:
    config = config or StreamingConfig(
        min_segment_sec=0.06,
        silence_hangover_sec=0.06,
        max_segment_sec=1.0,
        padding_sec=0.0,
    )
    captures: list[_FakeCapture] = []

    def _factory(
        control: StreamingControl,
        transcript: TranscriptBuffer,
        cfg: StreamingConfig,
    ) -> StreamingAudioCapture:
        cap = _FakeCapture(control, transcript, cfg)
        captures.append(cap)
        return cap  # type: ignore[return-value]

    session = StreamingSession(
        config=config,
        capture_factory=_factory,
        vad_factory=lambda c: _ScriptedVAD([]),
    )
    return session, captures


def test_session_start_transitions_to_running() -> None:
    session, captures = _make_session()
    assert session.state == StreamingState.STOPPED
    session.start()
    try:
        assert session.state == StreamingState.RUNNING
        assert len(captures) == 1
        assert captures[0].started == 1
    finally:
        session.stop()


def test_session_pause_then_resume_creates_new_capture() -> None:
    session, captures = _make_session()
    session.start()
    try:
        session.pause()
        assert session.state == StreamingState.PAUSED
        assert captures[0].stopped == 1
        assert session.control.pause_event.is_set()

        session.resume()
        assert session.state == StreamingState.RUNNING
        assert len(captures) == 2  # a fresh capture for resume
        assert captures[1].started == 1
        assert not session.control.pause_event.is_set()
    finally:
        session.stop()


def test_session_stop_is_idempotent() -> None:
    session, _ = _make_session()
    session.start()
    session.stop()
    assert session.state == StreamingState.STOPPED
    # Second stop must not raise or change state.
    session.stop()
    assert session.state == StreamingState.STOPPED


def test_session_pause_on_stopped_is_noop() -> None:
    session, _ = _make_session()
    assert session.state == StreamingState.STOPPED
    session.pause()
    assert session.state == StreamingState.STOPPED


def test_session_resume_on_running_is_noop() -> None:
    session, captures = _make_session()
    session.start()
    try:
        captures_before = len(captures)
        session.resume()  # already running
        assert session.state == StreamingState.RUNNING
        assert len(captures) == captures_before
    finally:
        session.stop()


def test_session_drain_results_returns_pushed_items() -> None:
    session, _ = _make_session()
    tr = TranscriptResult(0.0, 1.0, "hi")
    session.control.result_queue.put(tr)
    drained = session.drain_results()
    assert drained == [tr]
    # Second call returns nothing (queue is empty)
    assert session.drain_results() == []


# ---------------------------------------------------------------------------
# StreamingWorker
# ---------------------------------------------------------------------------


class _FakeModelManager:
    def __init__(self, return_text: str = "hello") -> None:
        self.return_text = return_text
        self.calls: list[np.ndarray] = []

    def transcribe_array(self, audio, model_name=None, language=None, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(audio)
        return {"text": self.return_text, "language": language or "en"}


def _loud_audio(samples: int = SAMPLE_RATE_HZ, amplitude: float = 0.3) -> np.ndarray:
    """Generate a non-silent sine buffer for worker tests."""
    t = np.arange(samples, dtype=np.float32) / SAMPLE_RATE_HZ
    return (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


class _StubInputStream:
    """Counts start/stop/close calls so we can verify capture lifecycle."""

    def __init__(self) -> None:
        self.start_count = 0
        self.stop_count = 0
        self.close_count = 0

    def start(self) -> None:
        self.start_count += 1

    def stop(self) -> None:
        self.stop_count += 1

    def close(self) -> None:
        self.close_count += 1


def test_capture_start_idempotent_against_leaked_stream(monkeypatch) -> None:
    """A second start() with a leaked stream stops the old one before opening a new."""
    from macscribe.core import streaming as streaming_mod

    streams: list[_StubInputStream] = []

    class _FakeSd:
        def InputStream(self, **kwargs):  # noqa: N802 (mimic real sd API)
            stub = _StubInputStream()
            streams.append(stub)
            return stub

    fake_sd = _FakeSd()
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", fake_sd)

    control = streaming_mod.StreamingControl()
    transcript = streaming_mod.TranscriptBuffer()
    config = streaming_mod.StreamingConfig()
    cap = streaming_mod.StreamingAudioCapture(control, transcript, config)

    cap.start()
    leaked = streams[0]
    # Simulate the leak: re-arm the internal handle without going through stop.
    cap._stream = leaked
    cap.start()

    assert leaked.stop_count == 1
    assert leaked.close_count == 1
    assert len(streams) == 2  # the second start created a fresh stream
    assert streams[1].start_count == 1
    cap.stop()


def test_worker_invokes_model_and_appends_to_transcript() -> None:
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text="ok")
    worker = StreamingWorker(control, config, fake, transcript)  # type: ignore[arg-type]
    worker.start()

    control.segment_queue.put(_loud_audio())

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not transcript.segments():
        time.sleep(0.05)

    control.stop_event.set()
    worker.join(timeout=2.0)

    segs = transcript.segments()
    assert len(segs) == 1
    assert segs[0].text == "ok"
    assert len(fake.calls) == 1


def test_worker_skips_empty_transcription() -> None:
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text="   ")  # whitespace only
    worker = StreamingWorker(control, config, fake, transcript)  # type: ignore[arg-type]
    worker.start()

    control.segment_queue.put(_loud_audio())
    time.sleep(0.3)
    control.stop_event.set()
    worker.join(timeout=2.0)

    assert transcript.segments() == []


def test_worker_drops_near_silent_segment_without_calling_model() -> None:
    """Quiet noise must not even reach Whisper, to avoid hallucinated fillers."""
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text="should not be used")
    worker = StreamingWorker(control, config, fake, transcript)  # type: ignore[arg-type]
    worker.start()

    control.segment_queue.put(np.zeros(SAMPLE_RATE_HZ, dtype=np.float32))
    time.sleep(0.3)
    control.stop_event.set()
    worker.join(timeout=2.0)

    assert transcript.segments() == []
    assert fake.calls == []
    # The segmenter still detected something — note_detected_segment fires
    # before the RMS gate runs.
    assert transcript.segments_detected == 1


def test_worker_filters_known_japanese_hallucination_filler() -> None:
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text="ご視聴ありがとうございました。")
    worker = StreamingWorker(control, config, fake, transcript)  # type: ignore[arg-type]
    worker.start()

    control.segment_queue.put(_loud_audio())
    time.sleep(0.3)
    control.stop_event.set()
    worker.join(timeout=2.0)

    assert transcript.segments() == []
    # Whisper was still called — we just discarded the output.
    assert len(fake.calls) == 1


def test_worker_filters_known_english_hallucination_filler() -> None:
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text=" Thank you for watching. ")
    worker = StreamingWorker(control, config, fake, transcript)  # type: ignore[arg-type]
    worker.start()

    control.segment_queue.put(_loud_audio())
    time.sleep(0.3)
    control.stop_event.set()
    worker.join(timeout=2.0)

    assert transcript.segments() == []


def test_worker_dedup_window_lets_old_repeats_through() -> None:
    """Same text re-emitted after the dedup window must NOT be filtered."""
    from macscribe.core import streaming as streaming_mod

    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text="同じ文")

    fake_clock = {"t": 0.0}

    def clock() -> float:
        return fake_clock["t"]

    worker = StreamingWorker(control, config, fake, transcript, clock=clock)  # type: ignore[arg-type]
    worker.start()

    # 1st emission at t=0
    control.segment_queue.put(_loud_audio())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and len(transcript.segments()) < 1:
        time.sleep(0.05)

    # 2nd emission still inside the window (t=2s) → must be dropped
    fake_clock["t"] = 2.0
    control.segment_queue.put(_loud_audio())
    time.sleep(0.3)
    assert len(transcript.segments()) == 1, "repeat inside window should be dropped"

    # 3rd emission outside the window (t=20s) → must pass
    fake_clock["t"] = 20.0
    control.segment_queue.put(_loud_audio())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and len(transcript.segments()) < 2:
        time.sleep(0.05)

    control.stop_event.set()
    worker.join(timeout=2.0)

    assert len(transcript.segments()) == 2


def test_worker_passes_quiet_input_post_agc_to_model() -> None:
    """Quiet but non-zero raw input must reach Whisper after AGC, not be gated."""
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()
    fake = _FakeModelManager(return_text="ok")
    worker = StreamingWorker(control, config, fake, transcript)  # type: ignore[arg-type]
    worker.start()

    # Raw RMS ≈ 0.0008 (below MIN_SEGMENT_RMS=0.0005 only marginally) — but
    # AGC pulls the peak up to ~0.7, so the post-AGC gate must accept it.
    quiet_speech = _loud_audio(amplitude=0.001)
    control.segment_queue.put(quiet_speech)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not transcript.segments():
        time.sleep(0.05)
    control.stop_event.set()
    worker.join(timeout=2.0)

    assert len(transcript.segments()) == 1
    assert len(fake.calls) == 1


def test_worker_reports_transcribe_errors_on_error_queue() -> None:
    config = StreamingConfig()
    control = StreamingControl()
    transcript = TranscriptBuffer()

    class _Boom:
        def transcribe_array(self, *a, **kw):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")

    worker = StreamingWorker(control, config, _Boom(), transcript)  # type: ignore[arg-type]
    worker.start()
    control.segment_queue.put(_loud_audio())

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and control.error_queue.empty():
        time.sleep(0.05)
    control.stop_event.set()
    worker.join(timeout=2.0)

    err = control.error_queue.get_nowait()
    assert err.kind == "transcribe"
    assert "boom" in err.message
    assert transcript.segments() == []
