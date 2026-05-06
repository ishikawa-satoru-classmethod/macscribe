"""Streamlit Web UI for macscribe."""

import fcntl
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components
from streamlit import session_state as ss
from streamlit_autorefresh import st_autorefresh

from macscribe.core.transcriber import Transcriber
from macscribe.core.models import MODELS, DEFAULT_MODEL, ModelManager
from macscribe.core.audio_devices import (
    get_system_default_input_name,
    list_input_devices,
    pick_default_input_device,
)
from macscribe.core.streaming import (
    UI_POLL_INTERVAL_MS,
    StreamingConfig,
    StreamingSession,
    StreamingState,
    amplitude_to_dbfs,
    dbfs_to_meter_norm,
)
from macscribe.formatters import VALID_FORMATS, get_formatter
from macscribe.config import TRANSLATIONS, UIConfig, get_translation
from macscribe.utils import format_file_size

REALTIME_SESSION_KEY = "_streaming_session"
REALTIME_LOCK_KEY = "_streaming_lock"


# User settings directory
USER_CONFIG_DIR = Path.home() / ".macscribe"
USER_CONFIG_FILE = USER_CONFIG_DIR / "ui_config.json"
LOCK_FILE = USER_CONFIG_DIR / "processing.lock"


# Page configuration
st.set_page_config(page_title="MacScribe", layout="wide")


def load_user_settings() -> dict:
    """Load user settings from file.

    Returns:
        Dictionary of user settings, empty dict if file doesn't exist.
    """
    try:
        if USER_CONFIG_FILE.exists():
            with open(USER_CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def save_user_settings(settings: dict) -> None:
    """Save user settings to file.

    Args:
        settings: Dictionary of user settings to save.
    """
    try:
        USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with open(USER_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def acquire_processing_lock() -> Optional[object]:
    """Try to acquire global processing lock.

    Returns:
        Lock file handle if successful, None if lock is already held.
    """
    try:
        USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        lock_file = open(LOCK_FILE, "w")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_file
    except (IOError, OSError):
        try:
            lock_file.close()
        except:
            pass
        return None


def release_processing_lock(lock_file: Optional[object]) -> None:
    """Release global processing lock.

    Args:
        lock_file: Lock file handle to release.
    """
    if lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()
        except:
            pass


def init_session_state():
    """Initialize session state variables."""
    if "ui_config" not in ss:
        ss.ui_config = UIConfig()

    # Load saved user settings
    saved_settings = load_user_settings()

    if "ui_lang" not in ss:
        ss.ui_lang = saved_settings.get("ui_lang", "en")

    if "model_size" not in ss:
        ss.model_size = saved_settings.get("model_size", DEFAULT_MODEL)

    if "transcription_lang" not in ss:
        ss.transcription_lang = saved_settings.get("transcription_lang", "auto")

    if "transcription_result" not in ss:
        ss.transcription_result = None

    if "processing" not in ss:
        ss.processing = False

    if "uploaded_file_name" not in ss:
        ss.uploaded_file_name = None

    if "uploaded_file_id" not in ss:
        ss.uploaded_file_id = None

    if "should_process" not in ss:
        ss.should_process = False

    if "error_message" not in ss:
        ss.error_message = None

    if "error_timestamp" not in ss:
        ss.error_timestamp = None

    if "update_check_done" not in ss:
        ss.update_check_done = False

    if "update_available" not in ss:
        ss.update_available = False

    if "update_confirmed" not in ss:
        ss.update_confirmed = False

    # Realtime tab state — only the lightweight UI selectors live here.
    # The actual session/threads/queues live in ss[REALTIME_SESSION_KEY].
    if "rt_vad_kind" not in ss:
        ss.rt_vad_kind = "volume"
    if "rt_volume_threshold_db" not in ss:
        ss.rt_volume_threshold_db = -50.0
    if "rt_input_device" not in ss:
        ss.rt_input_device = pick_default_input_device()


def t(key: str) -> str:
    """Get translated string for current language."""
    lang = ss.get("ui_lang", "en")
    if lang not in TRANSLATIONS:
        lang = "en"
    return get_translation(key, lang)


def render_sidebar():
    """Render sidebar with settings."""
    with st.sidebar:
        # Language selection
        languages = {
            "English": "en",
            "日本語": "ja",
            "한국어": "ko",
            "中文": "zh",
            "Bahasa Indonesia": "id",
            "हिन्दी": "hi",
        }
        current_lang = ss.get("ui_lang", "en")
        lang_list = list(languages.values())
        current_index = lang_list.index(current_lang) if current_lang in lang_list else 0

        selected_lang = st.selectbox(
            "UI Language / 言語 / 언어 / 语言 / Bahasa / भाषा",
            options=list(languages.keys()),
            index=current_index,
            key="language_selector",
        )

        new_lang = languages[selected_lang]
        if new_lang != ss.ui_lang:
            ss.ui_lang = new_lang
            # Save all user preferences
            save_user_settings(
                {
                    "ui_lang": ss.ui_lang,
                    "model_size": ss.model_size,
                    "transcription_lang": ss.transcription_lang,
                }
            )

        st.divider()

        # Model selection
        model_options = list(MODELS.keys())
        current_model = ss.get("model_size", DEFAULT_MODEL)
        current_model_index = (
            model_options.index(current_model)
            if current_model in model_options
            else model_options.index(DEFAULT_MODEL)
        )

        selected_model = st.selectbox(
            t("model_label"),
            options=model_options,
            format_func=lambda x: f"{x} - {t(f'model_{x}_desc')}",
            index=current_model_index,
        )

        if selected_model != ss.model_size:
            ss.model_size = selected_model
            # Save all user preferences
            save_user_settings(
                {
                    "ui_lang": ss.ui_lang,
                    "model_size": ss.model_size,
                    "transcription_lang": ss.transcription_lang,
                }
            )

        # Language selection for transcription
        language_options = ["auto"] + [
            "en",
            "ja",
            "zh",
            "es",
            "fr",
            "de",
            "ko",
            "ru",
            "pt",
            "it",
            "nl",
            "pl",
            "tr",
            "sv",
            "id",
            "hi",
            "ar",
            "vi",
            "th",
            "he",
        ]

        current_transcription_lang = ss.get("transcription_lang", "auto")
        current_lang_index = (
            language_options.index(current_transcription_lang)
            if current_transcription_lang in language_options
            else 0
        )

        selected_language = st.selectbox(
            t("language_label"),
            options=language_options,
            format_func=lambda x: t("language_auto") if x == "auto" else x.upper(),
            index=current_lang_index,
        )

        if selected_language != ss.transcription_lang:
            ss.transcription_lang = selected_language
            # Save all user preferences
            save_user_settings(
                {
                    "ui_lang": ss.ui_lang,
                    "model_size": ss.model_size,
                    "transcription_lang": ss.transcription_lang,
                }
            )

        return selected_model, selected_language if selected_language != "auto" else None


def check_model_update(model: str) -> tuple:
    """Check if model update is available.

    Args:
        model: Model name to check.

    Returns:
        Tuple of (needs_update, local_hash, remote_hash).
    """
    try:
        model_manager = ModelManager(auto_update=False)
        return model_manager.check_for_update(model)
    except Exception:
        return (False, None, None)


def download_model_update(model: str) -> bool:
    """Download model update.

    Args:
        model: Model name to update.

    Returns:
        True if successful, False otherwise.
    """
    try:
        model_manager = ModelManager(auto_update=False)
        return model_manager.download_update(model)
    except Exception:
        return False


def process_file(uploaded_file, model: str, language: str):
    """Process uploaded file and generate transcription."""
    try:
        # Track processing start time
        start_time = time.time()

        # Save uploaded file silently
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(uploaded_file.name).suffix
        ) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = Path(tmp_file.name)

        # Initialize transcriber silently (auto_update=False since we handle it in UI)
        transcriber = Transcriber(model_name=model, language=language, auto_update=False)

        # Check file type
        is_video = transcriber.audio_processor.is_video_file(tmp_path)
        needs_conversion = is_video or tmp_path.suffix.lower() != ".wav"

        # Step 1: Audio processing
        audio_status = st.empty()
        audio_progress = st.empty()

        if needs_conversion:
            # Show audio processing status
            if is_video:
                audio_status.markdown(f"⏳ {t('extracting_audio')}")
            else:
                audio_status.markdown(f"⏳ {t('converting_audio')}")

            # Shared state for progress tracking
            audio_progress_value = {"value": 0, "done": False, "error": None, "result": None}

            def audio_worker():
                """Worker thread for audio processing."""
                try:
                    result = transcriber.audio_processor.extract_audio(tmp_path)
                    audio_progress_value["result"] = result
                    audio_progress_value["done"] = True
                except Exception as e:
                    audio_progress_value["error"] = e
                    audio_progress_value["done"] = True

            # Start audio processing in background thread
            audio_thread = threading.Thread(target=audio_worker, daemon=True)
            audio_thread.start()

            # Update progress bar while processing
            start_time = time.time()
            while not audio_progress_value["done"]:
                elapsed = time.time() - start_time
                # Estimate progress based on typical processing time
                # Audio extraction typically takes 5-30 seconds depending on file size
                estimated_progress = min(95, int((elapsed / 30) * 100))
                audio_progress_value["value"] = estimated_progress
                audio_progress.progress(estimated_progress)
                time.sleep(0.1)

            # Wait for thread to complete
            audio_thread.join()

            # Check for errors
            if audio_progress_value["error"]:
                raise audio_progress_value["error"]

            audio_path = audio_progress_value["result"]

            # Mark audio processing as complete
            if is_video:
                audio_status.markdown(f"✅ **{t('extracting_audio')}**")
            else:
                audio_status.markdown(f"✅ **{t('converting_audio')}**")

            audio_progress.progress(100)
        else:
            # No conversion needed for WAV files
            audio_path = tmp_path
            audio_status.markdown("✅ **Audio file ready**")
            audio_progress.progress(100)

        # Step 2: Transcribe
        transcribe_status = st.empty()
        transcribe_progress = st.empty()

        transcribe_status.markdown(f"⏳ {t('transcribing')}")

        # Get audio duration for progress estimation
        duration = transcriber.audio_processor.get_audio_duration(audio_path)

        # Shared state for transcription progress
        transcribe_progress_value = {"value": 0, "done": False, "error": None, "result": None}

        def transcribe_worker():
            """Worker thread for transcription."""
            try:
                result = transcriber.model_manager.transcribe(
                    str(audio_path), model_name=model, language=language
                )
                transcribe_progress_value["result"] = result
                transcribe_progress_value["done"] = True
            except Exception as e:
                transcribe_progress_value["error"] = e
                transcribe_progress_value["done"] = True

        # Start transcription in background thread
        transcribe_thread = threading.Thread(target=transcribe_worker, daemon=True)
        transcribe_thread.start()

        # Update progress bar while transcribing
        start_time = time.time()
        while not transcribe_progress_value["done"]:
            elapsed = time.time() - start_time
            # Estimate progress based on audio duration
            # Transcription typically takes 1/4 to 1/2 of audio duration
            estimated_time = duration * 0.35
            estimated_progress = min(95, int((elapsed / estimated_time) * 100))
            transcribe_progress_value["value"] = estimated_progress
            transcribe_progress.progress(estimated_progress)
            time.sleep(0.1)

        # Wait for thread to complete
        transcribe_thread.join()

        # Check for errors
        if transcribe_progress_value["error"]:
            error = transcribe_progress_value["error"]
            error_msg = str(error)

            # Provide more helpful error messages
            if "out of memory" in error_msg.lower():
                st.error(
                    f"⚠️ Memory error with {model} model. "
                    f"Please try using a smaller model (e.g., 'small' or 'base')."
                )
                st.info("Tip: The 'small' model provides good accuracy with better performance.")
                raise error
            elif model == "medium" and (
                "timeout" in error_msg.lower() or "stuck" in error_msg.lower()
            ):
                st.error(
                    "⚠️ The medium model appears to be stuck. "
                    "This is a known issue with MLX Whisper. "
                    "Please use the 'small' model instead for better stability."
                )
                raise error
            else:
                raise transcribe_progress_value["error"]

        result = transcribe_progress_value["result"]

        # Add metadata to result
        result["metadata"] = {
            "input_file": str(tmp_path),
            "original_filename": uploaded_file.name,
            "model": model,
            "language": result.get("language", language),
            "duration": duration,
            "processing_time": time.time() - start_time,
        }

        # Mark transcription as complete
        transcribe_status.markdown(f"✅ **{t('transcribing')}**")
        transcribe_progress.progress(100)

        # Clean up temp files
        try:
            tmp_path.unlink()
        except:
            pass

        if needs_conversion and audio_path != tmp_path:
            try:
                audio_path.unlink()
            except:
                pass

        # Clean up macscribe temp files
        transcriber.cleanup()

        return result

    except Exception as e:
        st.error(f"{t('error')}: {str(e)}")
        return None


def render_results(result: Dict, formats: List[str]):
    """Render transcription results."""
    if not result:
        return

    st.success(t("success"))

    # File information
    with st.expander(t("file_info"), expanded=True):
        col1, col2, col3, col4 = st.columns(4)

        metadata = result.get("metadata", {})

        with col1:
            if "duration" in metadata:
                duration = metadata["duration"]
                minutes = int(duration // 60)
                seconds = int(duration % 60)
                st.metric(t("duration"), f"{minutes}:{seconds:02d}")

        with col2:
            detected_lang = result.get("language", "Unknown")
            st.metric(t("detected_language"), detected_lang.upper())

        with col3:
            model_used = metadata.get("model", "Unknown")
            st.metric(t("model_used"), model_used)

        with col4:
            if "processing_time" in metadata:
                processing_time = metadata["processing_time"]
                minutes = int(processing_time // 60)
                seconds = int(processing_time % 60)
                st.metric(t("processing_time"), f"{minutes}:{seconds:02d}")

    # Preview
    with st.expander(t("preview"), expanded=True):
        text = result.get("text", "")
        st.text_area("Transcription", text, height=300)

    # Download buttons
    st.subheader(t("download"))

    # Get original filename from metadata
    metadata = result.get("metadata", {})
    original_filename = metadata.get("original_filename", "transcription")
    # Remove extension from original filename
    base_filename = Path(original_filename).stem

    cols = st.columns(len(formats))
    for i, fmt in enumerate(formats):
        with cols[i]:
            formatter = get_formatter(fmt)
            formatted_content = formatter.format(result)
            download_filename = f"{base_filename}{formatter.extension}"

            st.download_button(
                label=download_filename,
                data=formatted_content,
                file_name=download_filename,
                mime="text/plain" if fmt != "json" else "application/json",
            )


def _build_streaming_config() -> StreamingConfig:
    """Snapshot the current sidebar/realtime selections into a config."""
    language = None if ss.transcription_lang == "auto" else ss.transcription_lang
    return StreamingConfig(
        model_name=ss.model_size,
        language=language,
        vad_kind=ss.rt_vad_kind,
        volume_threshold_db=float(ss.rt_volume_threshold_db),
        input_device=ss.rt_input_device,
    )


def _get_or_create_streaming_session() -> StreamingSession:
    """Lazily create the StreamingSession; survives Streamlit reruns."""
    if REALTIME_SESSION_KEY not in ss:
        ss[REALTIME_SESSION_KEY] = StreamingSession(_build_streaming_config())
    return ss[REALTIME_SESSION_KEY]


def _state_label_key(state: StreamingState) -> str:
    return {
        StreamingState.STOPPED: "realtime_state_stopped",
        StreamingState.STARTING: "realtime_state_starting",
        StreamingState.RUNNING: "realtime_state_running",
        StreamingState.PAUSED: "realtime_state_paused",
        StreamingState.STOPPING: "realtime_state_stopping",
        StreamingState.ERROR: "realtime_state_error",
    }.get(state, "realtime_state_stopped")


def render_realtime_tab() -> None:
    """Realtime microphone transcription tab."""
    session = _get_or_create_streaming_session()
    state = session.state

    can_edit_settings = state == StreamingState.STOPPED
    with st.expander(t("realtime_settings"), expanded=can_edit_settings):
        col_a, col_b = st.columns(2)
        with col_a:
            ss.rt_vad_kind = st.radio(
                t("realtime_vad_kind"),
                options=["volume", "silero_onnx"],
                format_func=lambda x: (
                    t("realtime_vad_volume_label")
                    if x == "volume"
                    else t("realtime_vad_silero_label")
                ),
                index=["volume", "silero_onnx"].index(ss.rt_vad_kind),
                disabled=not can_edit_settings,
                horizontal=False,
                key="rt_vad_kind_widget",
            )
        with col_b:
            ss.rt_volume_threshold_db = st.slider(
                t("realtime_volume_threshold"),
                min_value=-70.0,
                max_value=-10.0,
                value=float(ss.rt_volume_threshold_db),
                step=1.0,
                disabled=not can_edit_settings,
                key="rt_volume_threshold_widget",
                help="囁き声で拾わせたい時は -55 〜 -60 dBFS まで下げてください。下げすぎるとノイズも検出します。",
            )
        device_list = list_input_devices()
        device_options: List[str] = ["__default__"] + device_list
        current_dev = ss.rt_input_device or "__default__"
        if current_dev not in device_options:
            current_dev = "__default__"
        os_default_name = get_system_default_input_name()

        def _format_device(x: str) -> str:
            if x == "__default__":
                if os_default_name:
                    return f"{t('realtime_input_device_default')}: {os_default_name}"
                return t("realtime_input_device_default")
            if os_default_name and x == os_default_name:
                return f"{x}  (default)"
            return x

        chosen = st.selectbox(
            t("realtime_input_device"),
            options=device_options,
            index=device_options.index(current_dev),
            format_func=_format_device,
            disabled=not can_edit_settings,
            key="rt_input_device_widget",
        )
        ss.rt_input_device = None if chosen == "__default__" else chosen

    st.caption(f"● {t(_state_label_key(state))}")

    # Surface any worker errors that arrived since last rerun.
    for err in session.drain_errors():
        st.error(f"{t('realtime_state_error')}: {err.message}")
        if "PortAudio" in err.message or "permission" in err.message.lower():
            st.info(t("realtime_mic_permission_help"))

    def _do_start() -> None:
        session.update_config(_build_streaming_config())
        session.start()

    # (label key, key, action, set of states in which the button is enabled)
    button_specs = (
        ("realtime_start", "rt_btn_start", _do_start, {StreamingState.STOPPED}),
        ("realtime_pause", "rt_btn_pause", session.pause, {StreamingState.RUNNING}),
        ("realtime_resume", "rt_btn_resume", session.resume, {StreamingState.PAUSED}),
        (
            "realtime_stop",
            "rt_btn_stop",
            session.stop,
            {
                StreamingState.RUNNING,
                StreamingState.PAUSED,
                StreamingState.ERROR,
                StreamingState.STARTING,
            },
        ),
    )
    btn_cols = st.columns(len(button_specs))
    for col, (label_key, btn_key, action, enabled_states) in zip(btn_cols, button_specs):
        with col:
            if st.button(
                t(label_key),
                disabled=state not in enabled_states,
                key=btn_key,
                use_container_width=True,
            ):
                action()
                st.rerun()

    # Pull any pending segments out of the queue so as_text() reflects them.
    session.drain_results()
    transcript_text = session.transcript.as_text()

    # Live diagnostics: input level + segment/decode counts. Helps spot a
    # too-strict VAD threshold or a model that decodes to empty text.
    if state in (StreamingState.RUNNING, StreamingState.PAUSED, StreamingState.STARTING):
        peak = session.transcript.recent_peak
        peak_norm = peak / 32768.0 if peak else 0.0
        peak_db = amplitude_to_dbfs(peak_norm)
        # Map dB → meter fill (0 = -60 dB, 1 = 0 dB) so the bar is readable
        # at speech-level inputs around -30 to -10 dBFS.
        meter_fill = dbfs_to_meter_norm(peak_db)
        meter_cols = st.columns([3, 1, 1, 1])
        with meter_cols[0]:
            st.progress(meter_fill, text=f"🎙 {peak_db:.0f} dBFS")
        meter_cols[1].metric("Frames", session.transcript.frames_captured)
        meter_cols[2].metric("Detected", session.transcript.segments_detected)
        meter_cols[3].metric("Transcribed", len(session.transcript.segments()))

        # If the mic has been delivering near-silence for ≥ ~1.5 s, surface a
        # macOS-specific hint: most often it means the system input volume
        # slider is at 0 % or the wrong device is OS-default.
        frames = session.transcript.frames_captured
        zero_run = session.transcript.zero_frame_run
        if state == StreamingState.RUNNING and frames > 50 and zero_run > 50:
            st.warning(t("realtime_low_input_warning"))

        info = session.transcript.last_decode_info
        if info:
            st.caption(f"📝 直近のデコード: {info}")

    # Render the transcript inside a self-contained scrollable iframe so we
    # have full control over typography and scroll position. Trying to drive
    # Streamlit's own <textarea> from the iframe is fragile across versions.
    st.markdown(f"**{t('realtime_transcript_label')}**")
    display_text = transcript_text or t("realtime_no_audio")
    encoded_text = json.dumps(display_text)
    components.html(
        f"""
        <style>
        html, body {{ margin: 0; padding: 0; background: transparent; }}
        .rt-box {{
            height: 420px;
            overflow-y: auto;
            border: 1px solid #d0d3d8;
            border-radius: 0.5rem;
            padding: 14px 16px;
            background: #ffffff;
            color: #111111;
            font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans",
                         "Yu Gothic UI", system-ui, sans-serif;
            font-size: 0.95rem;
            line-height: 1.6;
            white-space: pre-wrap;
            word-break: break-word;
        }}
        </style>
        <div class="rt-box" id="rt-transcript-box"></div>
        <script>
            const box = document.getElementById('rt-transcript-box');
            box.innerText = {encoded_text};
            box.scrollTop = box.scrollHeight;
        </script>
        """,
        height=440,
    )

    # Output buttons: text formats first, then a second row with the
    # clipboard button and the WAV download side by side.
    if transcript_text:
        result_dict = session.transcript.to_result_dict()
        fmt_cols = st.columns(len(VALID_FORMATS))
        for idx, fmt in enumerate(sorted(VALID_FORMATS)):
            formatter = get_formatter(fmt)
            content = formatter.format(result_dict)
            fmt_cols[idx].download_button(
                label=fmt.upper(),
                data=content,
                file_name=f"realtime_transcript{formatter.extension}",
                mime="application/json" if fmt == "json" else "text/plain",
                key=f"rt_dl_{fmt}",
                use_container_width=True,
            )

        action_cols = st.columns(2)
        with action_cols[0]:
            encoded = json.dumps(transcript_text)
            components.html(
                f"""
                <style>
                html, body {{ margin: 0; padding: 0; }}
                </style>
                <button id=\"rt-copy-btn\" style=\"font: inherit; width: 100%; padding: 0.4rem 0.9rem; border-radius: 0.4rem; border: 1px solid #ccc; background: #fff; cursor: pointer;\">📋 {t("realtime_copy_clipboard")}</button>
                <script>
                const btn = document.getElementById('rt-copy-btn');
                btn.addEventListener('click', async () => {{
                    try {{
                        await navigator.clipboard.writeText({encoded});
                        btn.innerText = '✓ ' + btn.innerText;
                    }} catch (e) {{
                        btn.innerText = '⚠ ' + btn.innerText;
                    }}
                }});
                </script>
                """,
                height=46,
            )
        with action_cols[1]:
            if session.transcript.has_audio():
                wav_bytes = session.transcript.to_wav_bytes()
                st.download_button(
                    label=t("realtime_download_wav"),
                    data=wav_bytes,
                    file_name="realtime_recording.wav",
                    mime="audio/wav",
                    key="rt_dl_wav",
                    use_container_width=True,
                )

    if state == StreamingState.STOPPED and session.transcript.has_audio():
        if st.button(t("realtime_clear"), key="rt_btn_clear"):
            session.transcript.reset()
            st.rerun()

    # While the pipeline is actively recording, ask Streamlit to rerun so
    # newly transcribed segments appear without user interaction. PAUSED
    # produces no new results so we don't poll there; STARTING/STOPPING are
    # transient and the next button press picks up the state change.
    if state == StreamingState.RUNNING:
        st_autorefresh(interval=UI_POLL_INTERVAL_MS, limit=None, key="rt_autorefresh")


def render_file_tab(selected_model, selected_language):
    """Existing file-upload transcription flow."""
    with st.expander(t("instructions_title"), expanded=False):
        st.markdown(
            f"""
            1. {t("instructions_step1")}
            2. {t("instructions_step2")}
            3. {t("instructions_step3")}
            4. {t("instructions_step4")}
            """
        )

    # Main content
    # File upload
    uploaded_file = st.file_uploader(
        t("upload_label"),
        type=["mp4", "mov", "avi", "mkv", "webm", "mp3", "wav", "m4a", "flac", "aac", "ogg", "wma"],
        help="Maximum file size: 20GB",
    )

    if uploaded_file is not None:
        # Streamlit assigns a unique file_id per upload event, so re-uploading the
        # same file produces a new id and triggers a reset (matching the behavior
        # of uploading a different file).
        current_file_id = (
            getattr(uploaded_file, "file_id", None) or f"{uploaded_file.name}:{uploaded_file.size}"
        )

        if ss.uploaded_file_id != current_file_id:
            # Clear previous transcription result and reset processing state
            ss.transcription_result = None
            ss.processing = False
            ss.should_process = False
            ss.update_check_done = False
            ss.update_available = False
            ss.update_confirmed = False
            # Update file identity
            ss.uploaded_file_id = current_file_id
            ss.uploaded_file_name = uploaded_file.name

        # Display file info
        file_size = len(uploaded_file.getvalue())
        st.info(f"{uploaded_file.name} ({format_file_size(file_size)})")

        # Process button
        if st.button(t("transcribe_button"), type="primary", disabled=ss.processing):
            ss.processing = True
            ss.should_process = True
            ss.update_check_done = False
            ss.update_available = False
            ss.update_confirmed = False
            st.rerun()
    else:
        # No file uploaded, clear state
        if ss.uploaded_file_id is not None:
            ss.uploaded_file_id = None
            ss.uploaded_file_name = None
            ss.transcription_result = None
            ss.processing = False
            ss.update_check_done = False
            ss.update_available = False
            ss.update_confirmed = False

    # Execute processing if flag is set
    if ss.should_process and uploaded_file is not None:
        # Step 1: Check for model updates (only once)
        if not ss.update_check_done:
            with st.spinner(t("checking_updates")):
                needs_update, _, _ = check_model_update(selected_model)
            ss.update_check_done = True
            ss.update_available = needs_update

            if needs_update:
                # Show update dialog and wait for user decision
                st.rerun()
            else:
                # No update needed, proceed with processing
                ss.update_confirmed = True
                st.rerun()

        # Step 2: Show update confirmation dialog if update available
        if ss.update_available and not ss.update_confirmed:
            st.warning(t("update_available_message").format(model=selected_model))
            col1, col2 = st.columns(2)
            with col1:
                if st.button(t("update_yes"), key="update_yes", type="primary"):
                    with st.spinner(t("downloading")):
                        download_model_update(selected_model)
                    st.success(t("update_complete"))
                    ss.update_confirmed = True
                    st.rerun()
            with col2:
                if st.button(t("update_no"), key="update_no"):
                    ss.update_confirmed = True
                    st.rerun()
            # Wait for user choice, don't proceed yet
            return

        # Step 3: Process the file after update confirmation
        if ss.update_confirmed:
            ss.should_process = False

            # Try to acquire global processing lock
            lock = acquire_processing_lock()
            if lock is None:
                # Another session is processing - save error message with timestamp
                ss.error_message = t("processing_locked")
                ss.error_timestamp = time.time()
                ss.processing = False
                ss.update_check_done = False
                ss.update_available = False
                ss.update_confirmed = False
                st.rerun()
            else:
                # Lock acquired, proceed with processing
                try:
                    ss.transcription_result = process_file(
                        uploaded_file, selected_model, selected_language
                    )
                finally:
                    # Always release lock
                    release_processing_lock(lock)
                    ss.update_check_done = False
                    ss.update_available = False
                    ss.update_confirmed = False
                st.rerun()

    # Results section
    if ss.transcription_result:
        st.markdown("---")
        # Always show all output formats
        all_formats = ["txt", "json", "srt", "vtt"]
        render_results(ss.transcription_result, all_formats)


def main():
    """Main Streamlit app: file transcription + realtime tabs."""
    init_session_state()

    selected_model, selected_language = render_sidebar()

    # Trim the large default top padding above the title, plus tab tweaks.
    # Multiple selectors cover different Streamlit versions.
    st.markdown(
        """
        <style>
        .block-container,
        [data-testid="stAppViewBlockContainer"],
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.2rem !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 1rem;
        }
        .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
            font-size: 1.1rem;
        }
        .stTabs [data-baseweb="tab-list"] button {
            padding: 0.5rem 1.1rem;
        }
        .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] p {
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title(t("app_name"))

    if ss.error_message and ss.error_timestamp:
        elapsed = time.time() - ss.error_timestamp
        if elapsed < 15:
            st.error(ss.error_message)
        else:
            ss.error_message = None
            ss.error_timestamp = None

    tab_file, tab_realtime = st.tabs([t("tab_file"), t("tab_realtime")])
    with tab_file:
        render_file_tab(selected_model, selected_language)
    with tab_realtime:
        render_realtime_tab()


if __name__ == "__main__":
    main()
