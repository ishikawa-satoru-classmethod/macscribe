"""Configuration management for macscribe."""

from pathlib import Path
from typing import List, Optional

import toml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .core.models import MODELS, DEFAULT_MODEL
from .formatters import VALID_FORMATS


class TranscriberConfig(BaseModel):
    """Configuration model for macscribe settings."""

    model: str = Field(
        default=DEFAULT_MODEL,
        description="Whisper model to use"
    )
    language: Optional[str] = Field(
        default=None,
        description="Language code for transcription"
    )
    output_formats: List[str] = Field(
        default_factory=lambda: ['txt'],
        description="List of output formats"
    )
    output_dir: Path = Field(
        default=Path('./output'),
        description="Default output directory"
    )
    verbose: bool = Field(
        default=False,
        description="Show detailed progress"
    )
    temp_dir: Optional[Path] = Field(
        default=None,
        description="Directory for temporary files"
    )

    @field_validator('model')
    @classmethod
    def validate_model(cls, v: str) -> str:
        """Validate model name."""
        if v not in MODELS:
            raise ValueError(f"Invalid model: {v}. Valid models: {', '.join(MODELS.keys())}")
        return v

    @field_validator('output_formats')
    @classmethod
    def validate_formats(cls, v: List[str]) -> List[str]:
        """Validate output formats."""
        for fmt in v:
            if fmt not in VALID_FORMATS:
                raise ValueError(f"Invalid format: {fmt}. Valid formats: {', '.join(sorted(VALID_FORMATS))}")
        return v

    @field_validator('language')
    @classmethod
    def validate_language(cls, v: Optional[str]) -> Optional[str]:
        """Validate language code."""
        if v is not None and len(v) != 2:
            raise ValueError("Language code must be 2 characters (e.g., 'en', 'ja')")
        return v

    model_config = ConfigDict(use_enum_values=True, validate_assignment=True)


class UIConfig(BaseModel):
    """Configuration for UI settings."""

    language: str = Field(
        default='en',
        description="UI language (en, ja, ko, zh, id, hi)"
    )
    theme: str = Field(
        default='light',
        description="UI theme"
    )
    max_upload_size_mb: int = Field(
        default=20480,  # 20GB
        description="Maximum upload size in MB"
    )

    @field_validator('language')
    @classmethod
    def validate_ui_language(cls, v: str) -> str:
        """Validate UI language."""
        if v not in TRANSLATIONS:
            raise ValueError(f"Invalid UI language: {v}. Valid languages: {', '.join(sorted(TRANSLATIONS))}")
        return v


class AppConfig(BaseModel):
    """Main application configuration."""

    transcriber: TranscriberConfig = Field(
        default_factory=TranscriberConfig,
        description="Transcriber settings"
    )
    ui: UIConfig = Field(
        default_factory=UIConfig,
        description="UI settings"
    )

    @classmethod
    def load_from_file(cls, config_path: Path) -> 'AppConfig':
        """Load configuration from TOML file.

        Args:
            config_path: Path to TOML configuration file.

        Returns:
            AppConfig instance.

        Raises:
            FileNotFoundError: If config file doesn't exist.
            ValueError: If config file is invalid.
        """
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        try:
            config_data = toml.load(config_path)
            return cls(**config_data)
        except Exception as e:
            raise ValueError(f"Failed to load configuration: {e}") from e

    def save_to_file(self, config_path: Path) -> None:
        """Save configuration to TOML file.

        Args:
            config_path: Path where to save the configuration.
        """
        config_path.parent.mkdir(parents=True, exist_ok=True)

        # mode='json' lets pydantic stringify Path/Enum/etc. so toml can serialize them
        config_dict = self.model_dump(mode='json')

        with open(config_path, 'w') as f:
            toml.dump(config_dict, f)

    def merge_with_cli_args(self, **kwargs) -> 'AppConfig':
        """Merge configuration with CLI arguments.

        CLI arguments take precedence over config file values.

        Args:
            **kwargs: CLI arguments to merge.

        Returns:
            New AppConfig instance with merged values.
        """
        config_dict = self.model_dump()

        # Map CLI args to config structure
        if 'model' in kwargs and kwargs['model']:
            config_dict['transcriber']['model'] = kwargs['model']

        if 'language' in kwargs and kwargs['language']:
            config_dict['transcriber']['language'] = kwargs['language']

        if 'formats' in kwargs and kwargs['formats']:
            config_dict['transcriber']['output_formats'] = list(kwargs['formats'])

        if 'output' in kwargs and kwargs['output']:
            config_dict['transcriber']['output_dir'] = kwargs['output']

        if 'verbose' in kwargs:
            config_dict['transcriber']['verbose'] = kwargs['verbose']

        return AppConfig(**config_dict)


def create_sample_config(path: Path) -> None:
    """Create a sample configuration file.

    Args:
        path: Path where to create the sample config.
    """
    sample_config = AppConfig(
        transcriber=TranscriberConfig(
            model='medium',
            language='ja',
            output_formats=['txt', 'srt'],
            output_dir=Path('./output'),
            verbose=True
        ),
        ui=UIConfig(
            language='en',
            theme='light',
            max_upload_size_mb=20480
        )
    )

    sample_config.save_to_file(path)


# UI translations
TRANSLATIONS = {
    'en': {
        'app_name': 'MacScribe',
        'app_title': 'Video and audio transcription',
        'upload_label': 'Select the video or audio file you want to transcribe.',
        'model_label': 'Model Size',
        'language_label': 'Language',
        'language_auto': 'Auto-detect',
        'transcribe_button': 'Transcribe',
        'extracting_audio': 'Extracting audio...',
        'converting_audio': 'Converting audio format...',
        'transcribing': 'Transcribing audio...',
        'success': 'Transcription Complete!',
        'error': 'Error',
        'download': 'Download',
        'preview': 'Preview',
        'file_info': 'File Information',
        'duration': 'Duration',
        'detected_language': 'Detected Language',
        'model_used': 'Model Used',
        'processing_time': 'Processing Time',
        'instructions_title': 'Instructions',
        'instructions_step1': 'Select settings in the sidebar',
        'instructions_step2': 'Upload a video or audio file',
        'instructions_step3': 'Click Transcribe to start',
        'instructions_step4': 'Download results in your preferred format',
        'processing_locked': 'Another session is currently processing. Please wait and try again.',
        'model_tiny_desc': 'Fastest model with lowest accuracy',
        'model_base_desc': 'Fast model with basic accuracy',
        'model_small_desc': 'Balanced speed and accuracy',
        'model_medium_desc': 'High accuracy with slower speed (default)',
        'model_large_desc': 'Highest accuracy, full multilingual (large-v3, slowest)',
        'update_available_message': 'A new version of the {model} model is available. Do you want to update?',
        'update_yes': 'Update',
        'update_no': 'Skip',
        'downloading': 'Downloading update...',
        'update_complete': 'Model updated successfully',
        'checking_updates': 'Checking for model updates...',
        'tab_file': 'Video / Audio transcription',
        'tab_realtime': 'Realtime transcription (experimental)',
        'realtime_start': 'Start',
        'realtime_pause': 'Pause',
        'realtime_resume': 'Resume',
        'realtime_stop': 'Stop',
        'realtime_state_stopped': 'Stopped',
        'realtime_state_starting': 'Starting…',
        'realtime_state_running': 'Recording…',
        'realtime_state_paused': 'Paused',
        'realtime_state_stopping': 'Stopping…',
        'realtime_state_error': 'Error',
        'realtime_transcript_label': 'Transcript (latest at the bottom)',
        'realtime_no_audio': 'No audio captured yet.',
        'realtime_settings': 'Realtime settings',
        'realtime_vad_kind': 'Speech detection method',
        'realtime_vad_volume_label': 'Volume threshold (lightweight)',
        'realtime_vad_silero_label': 'Silero VAD (ONNX, higher accuracy)',
        'realtime_volume_threshold': 'Volume threshold (dBFS)',
        'realtime_input_device': 'Input device',
        'realtime_input_device_default': 'System default',
        'realtime_download_wav': 'Download recording (WAV)',
        'realtime_copy_clipboard': 'Copy transcript to clipboard',
        'realtime_clear': 'Clear transcript',
        'realtime_mic_permission_help': 'Grant microphone access in System Settings → Privacy & Security → Microphone, then restart MacScribe.',
        'realtime_locked_help': 'A file transcription is in progress in another tab. Stop it before starting realtime mode.',
        'realtime_low_input_warning': 'Mic input level is very low. Open System Settings → Sound → Input and raise the input volume, or pick the correct microphone.',
    },
    'ja': {
        'app_name': 'MacScribe',
        'app_title': '動画・音声文字起こし',
        'upload_label': '文字起こしする動画または音声ファイルを選択してください',
        'model_label': 'モデルサイズ',
        'language_label': '言語',
        'language_auto': '自動検出',
        'transcribe_button': '文字起こし開始',
        'extracting_audio': '音声を抽出中...',
        'converting_audio': '音声形式を変換中...',
        'transcribing': '文字起こし中...',
        'success': '文字起こし完了！',
        'error': 'エラー',
        'download': 'ダウンロード',
        'preview': 'プレビュー',
        'file_info': 'ファイル情報',
        'duration': '長さ',
        'detected_language': '検出された言語',
        'model_used': '使用モデル',
        'processing_time': '処理時間',
        'instructions_title': '使い方',
        'instructions_step1': 'サイドバーで設定を選択',
        'instructions_step2': 'ビデオまたはオーディオファイルをアップロード',
        'instructions_step3': '文字起こし開始ボタンをクリック',
        'instructions_step4': '好みの形式で結果をダウンロード',
        'processing_locked': '別のセッションが処理中です。しばらく待ってから再試行してください。',
        'model_tiny_desc': '最速だが精度は最低',
        'model_base_desc': '高速で基本的な精度',
        'model_small_desc': 'スピードと精度のバランス',
        'model_medium_desc': '高精度だが速度は遅い（デフォルト）',
        'model_large_desc': '最高精度・多言語フル対応（large-v3、最も低速）',
        'update_available_message': '{model}モデルの新しいバージョンがあります。更新しますか？',
        'update_yes': '更新する',
        'update_no': 'スキップ',
        'downloading': 'ダウンロード中...',
        'update_complete': 'モデルを更新しました',
        'checking_updates': 'モデルの更新を確認中...',
        'tab_file': '動画・音声文字起こし',
        'tab_realtime': 'リアルタイム文字起こし (experimental)',
        'realtime_start': '開始',
        'realtime_pause': '中断',
        'realtime_resume': '再開',
        'realtime_stop': '停止',
        'realtime_state_stopped': '停止中',
        'realtime_state_starting': '開始中…',
        'realtime_state_running': '録音中…',
        'realtime_state_paused': '中断中',
        'realtime_state_stopping': '停止中…',
        'realtime_state_error': 'エラー',
        'realtime_transcript_label': '文字起こし結果（最新は一番下）',
        'realtime_no_audio': 'まだ録音されていません',
        'realtime_settings': 'リアルタイム設定',
        'realtime_vad_kind': '発話検出方式',
        'realtime_vad_volume_label': '音量しきい値（軽量）',
        'realtime_vad_silero_label': 'Silero VAD（ONNX、高精度）',
        'realtime_volume_threshold': '音量しきい値（dBFS）',
        'realtime_input_device': '入力デバイス',
        'realtime_input_device_default': 'システム既定',
        'realtime_download_wav': '録音音声をダウンロード（WAV）',
        'realtime_copy_clipboard': '文字起こしをクリップボードにコピー',
        'realtime_clear': '文字起こしをクリア',
        'realtime_mic_permission_help': 'システム設定 → プライバシーとセキュリティ → マイク でアクセスを許可し、MacScribe を再起動してください。',
        'realtime_locked_help': '他のタブでファイル文字起こしが実行中です。停止してからリアルタイムを開始してください。',
        'realtime_low_input_warning': 'マイクの入力レベルが極端に低いようです。システム設定 → サウンド → 入力 で入力ボリュームを上げるか、正しいマイクを選択してください。',
    },
    'ko': {
        'app_name': 'MacScribe',
        'app_title': '동영상 및 오디오 전사',
        'upload_label': '전사할 비디오 또는 오디오 파일을 선택하세요',
        'model_label': '모델 크기',
        'language_label': '언어',
        'language_auto': '자동 감지',
        'transcribe_button': '전사 시작',
        'extracting_audio': '오디오 추출 중...',
        'converting_audio': '오디오 형식 변환 중...',
        'transcribing': '전사 중...',
        'success': '전사 완료!',
        'error': '오류',
        'download': '다운로드',
        'preview': '미리보기',
        'file_info': '파일 정보',
        'duration': '길이',
        'detected_language': '감지된 언어',
        'model_used': '사용된 모델',
        'processing_time': '처리 시간',
        'instructions_title': '사용 방법',
        'instructions_step1': '사이드바에서 설정 선택',
        'instructions_step2': '비디오 또는 오디오 파일 업로드',
        'instructions_step3': '전사 시작 버튼 클릭',
        'instructions_step4': '원하는 형식으로 결과 다운로드',
        'processing_locked': '다른 세션이 처리 중입니다. 잠시 후 다시 시도하세요.',
        'model_tiny_desc': '가장 빠르지만 정확도가 가장 낮음',
        'model_base_desc': '빠르고 기본적인 정확도',
        'model_small_desc': '속도와 정확도의 균형',
        'model_medium_desc': '높은 정확도지만 속도가 느림(기본값)',
        'model_large_desc': '최고 정확도, 전체 다국어 지원 (large-v3, 가장 느림)',
        'update_available_message': '{model} 모델의 새 버전이 있습니다. 업데이트하시겠습니까?',
        'update_yes': '업데이트',
        'update_no': '건너뛰기',
        'downloading': '다운로드 중...',
        'update_complete': '모델이 업데이트되었습니다',
        'checking_updates': '모델 업데이트 확인 중...',
        'tab_file': '비디오・오디오 전사',
        'tab_realtime': '실시간 전사 (experimental)',
        'realtime_start': '시작',
        'realtime_pause': '일시 정지',
        'realtime_resume': '재개',
        'realtime_stop': '중지',
        'realtime_state_stopped': '중지됨',
        'realtime_state_starting': '시작 중…',
        'realtime_state_running': '녹음 중…',
        'realtime_state_paused': '일시 정지됨',
        'realtime_state_stopping': '중지 중…',
        'realtime_state_error': '오류',
        'realtime_transcript_label': '전사 결과 (최신이 아래)',
        'realtime_no_audio': '아직 녹음된 오디오가 없습니다',
        'realtime_settings': '실시간 설정',
        'realtime_vad_kind': '음성 감지 방식',
        'realtime_vad_volume_label': '음량 임계값 (가벼움)',
        'realtime_vad_silero_label': 'Silero VAD (ONNX, 고정밀)',
        'realtime_volume_threshold': '음량 임계값 (dBFS)',
        'realtime_input_device': '입력 장치',
        'realtime_input_device_default': '시스템 기본값',
        'realtime_download_wav': '녹음 다운로드 (WAV)',
        'realtime_copy_clipboard': '전사 결과를 클립보드에 복사',
        'realtime_clear': '전사 결과 지우기',
        'realtime_mic_permission_help': '시스템 설정 → 개인정보 보호 및 보안 → 마이크 에서 접근을 허용한 후 MacScribe를 다시 시작하세요.',
        'realtime_locked_help': '다른 탭에서 파일 전사가 실행 중입니다. 중지한 후 실시간 모드를 시작하세요.',
        'realtime_low_input_warning': '마이크 입력 레벨이 매우 낮습니다. 시스템 설정 → 사운드 → 입력 에서 입력 볼륨을 높이거나 올바른 마이크를 선택하세요.',
    },
    'zh': {
        'app_name': 'MacScribe',
        'app_title': '视频和音频转录',
        'upload_label': '选择要转录的视频或音频文件',
        'model_label': '模型大小',
        'language_label': '语言',
        'language_auto': '自动检测',
        'transcribe_button': '开始转录',
        'extracting_audio': '正在提取音频...',
        'converting_audio': '正在转换音频格式...',
        'transcribing': '正在转录...',
        'success': '转录完成！',
        'error': '错误',
        'download': '下载',
        'preview': '预览',
        'file_info': '文件信息',
        'duration': '时长',
        'detected_language': '检测到的语言',
        'model_used': '使用的模型',
        'processing_time': '处理时间',
        'instructions_title': '使用说明',
        'instructions_step1': '在侧边栏选择设置',
        'instructions_step2': '上传视频或音频文件',
        'instructions_step3': '点击开始转录按钮',
        'instructions_step4': '下载所需格式的结果',
        'processing_locked': '另一个会话正在处理中，请稍后重试。',
        'model_tiny_desc': '最快但准确度最低',
        'model_base_desc': '快速且基本准确',
        'model_small_desc': '速度和准确度平衡',
        'model_medium_desc': '高准确度但速度较慢（默认）',
        'model_large_desc': '最高准确度，完整多语言支持（large-v3，最慢）',
        'update_available_message': '{model}模型有新版本可用。是否更新？',
        'update_yes': '更新',
        'update_no': '跳过',
        'downloading': '下载中...',
        'update_complete': '模型更新成功',
        'checking_updates': '正在检查模型更新...',
        'tab_file': '视频・音频转录',
        'tab_realtime': '实时转录 (experimental)',
        'realtime_start': '开始',
        'realtime_pause': '暂停',
        'realtime_resume': '继续',
        'realtime_stop': '停止',
        'realtime_state_stopped': '已停止',
        'realtime_state_starting': '启动中…',
        'realtime_state_running': '录音中…',
        'realtime_state_paused': '已暂停',
        'realtime_state_stopping': '停止中…',
        'realtime_state_error': '错误',
        'realtime_transcript_label': '转录结果（最新内容在底部）',
        'realtime_no_audio': '尚未录制音频',
        'realtime_settings': '实时设置',
        'realtime_vad_kind': '语音检测方法',
        'realtime_vad_volume_label': '音量阈值（轻量）',
        'realtime_vad_silero_label': 'Silero VAD（ONNX，高精度）',
        'realtime_volume_threshold': '音量阈值（dBFS）',
        'realtime_input_device': '输入设备',
        'realtime_input_device_default': '系统默认',
        'realtime_download_wav': '下载录音（WAV）',
        'realtime_copy_clipboard': '将转录复制到剪贴板',
        'realtime_clear': '清除转录',
        'realtime_mic_permission_help': '请在 系统设置 → 隐私与安全性 → 麦克风 中授予访问权限，然后重新启动 MacScribe。',
        'realtime_locked_help': '另一个标签页正在进行文件转录。请先停止再开始实时模式。',
        'realtime_low_input_warning': '麦克风输入电平过低。请在 系统设置 → 声音 → 输入 中提高输入音量，或选择正确的麦克风。',
    },
    'id': {
        'app_name': 'MacScribe',
        'app_title': 'Transkripsi video dan audio',
        'upload_label': 'Pilih file video atau audio yang ingin Anda transkripsikan',
        'model_label': 'Ukuran Model',
        'language_label': 'Bahasa',
        'language_auto': 'Deteksi otomatis',
        'transcribe_button': 'Transkripsi',
        'extracting_audio': 'Mengekstrak audio...',
        'converting_audio': 'Mengonversi format audio...',
        'transcribing': 'Mentranskripsi audio...',
        'success': 'Transkripsi Selesai!',
        'error': 'Kesalahan',
        'download': 'Unduh',
        'preview': 'Pratinjau',
        'file_info': 'Informasi File',
        'duration': 'Durasi',
        'detected_language': 'Bahasa Terdeteksi',
        'model_used': 'Model yang Digunakan',
        'processing_time': 'Waktu Pemrosesan',
        'instructions_title': 'Petunjuk',
        'instructions_step1': 'Pilih pengaturan di bilah samping',
        'instructions_step2': 'Unggah file video atau audio',
        'instructions_step3': 'Klik Transkripsi untuk memulai',
        'instructions_step4': 'Unduh hasil dalam format pilihan Anda',
        'processing_locked': 'Sesi lain sedang memproses. Mohon tunggu dan coba lagi.',
        'model_tiny_desc': 'Model tercepat dengan akurasi terendah',
        'model_base_desc': 'Model cepat dengan akurasi dasar',
        'model_small_desc': 'Keseimbangan kecepatan dan akurasi',
        'model_medium_desc': 'Akurasi tinggi dengan kecepatan lebih lambat (default)',
        'model_large_desc': 'Akurasi tertinggi, multibahasa penuh (large-v3, paling lambat)',
        'update_available_message': 'Versi baru dari model {model} tersedia. Apakah Anda ingin memperbarui?',
        'update_yes': 'Perbarui',
        'update_no': 'Lewati',
        'downloading': 'Mengunduh pembaruan...',
        'update_complete': 'Model berhasil diperbarui',
        'checking_updates': 'Memeriksa pembaruan model...',
        'tab_file': 'Transkripsi video/audio',
        'tab_realtime': 'Transkripsi waktu nyata (experimental)',
        'realtime_start': 'Mulai',
        'realtime_pause': 'Jeda',
        'realtime_resume': 'Lanjutkan',
        'realtime_stop': 'Hentikan',
        'realtime_state_stopped': 'Berhenti',
        'realtime_state_starting': 'Memulai…',
        'realtime_state_running': 'Merekam…',
        'realtime_state_paused': 'Dijeda',
        'realtime_state_stopping': 'Menghentikan…',
        'realtime_state_error': 'Kesalahan',
        'realtime_transcript_label': 'Transkrip (terbaru di bawah)',
        'realtime_no_audio': 'Belum ada audio yang direkam',
        'realtime_settings': 'Pengaturan waktu nyata',
        'realtime_vad_kind': 'Metode deteksi suara',
        'realtime_vad_volume_label': 'Ambang volume (ringan)',
        'realtime_vad_silero_label': 'Silero VAD (ONNX, lebih akurat)',
        'realtime_volume_threshold': 'Ambang volume (dBFS)',
        'realtime_input_device': 'Perangkat masukan',
        'realtime_input_device_default': 'Bawaan sistem',
        'realtime_download_wav': 'Unduh rekaman (WAV)',
        'realtime_copy_clipboard': 'Salin transkrip ke papan klip',
        'realtime_clear': 'Hapus transkrip',
        'realtime_mic_permission_help': 'Berikan akses mikrofon di Pengaturan Sistem → Privasi & Keamanan → Mikrofon, lalu mulai ulang MacScribe.',
        'realtime_locked_help': 'Transkripsi file sedang berjalan di tab lain. Hentikan terlebih dahulu sebelum memulai mode waktu nyata.',
        'realtime_low_input_warning': 'Level input mikrofon sangat rendah. Buka Pengaturan Sistem → Suara → Input untuk menaikkan volume input, atau pilih mikrofon yang benar.',
    },
    'hi': {
        'app_name': 'MacScribe',
        'app_title': 'वीडियो और ऑडियो ट्रांसक्रिप्शन',
        'upload_label': 'वह वीडियो या ऑडियो फ़ाइल चुनें जिसे आप ट्रांसक्राइब करना चाहते हैं',
        'model_label': 'मॉडल आकार',
        'language_label': 'भाषा',
        'language_auto': 'स्वतः पहचान',
        'transcribe_button': 'ट्रांसक्राइब करें',
        'extracting_audio': 'ऑडियो निकाला जा रहा है...',
        'converting_audio': 'ऑडियो प्रारूप परिवर्तित किया जा रहा है...',
        'transcribing': 'ऑडियो ट्रांसक्राइब किया जा रहा है...',
        'success': 'ट्रांसक्रिप्शन पूर्ण!',
        'error': 'त्रुटि',
        'download': 'डाउनलोड',
        'preview': 'पूर्वावलोकन',
        'file_info': 'फ़ाइल जानकारी',
        'duration': 'अवधि',
        'detected_language': 'पहचानी गई भाषा',
        'model_used': 'उपयोग किया गया मॉडल',
        'processing_time': 'प्रसंस्करण समय',
        'instructions_title': 'निर्देश',
        'instructions_step1': 'साइडबार में सेटिंग्स चुनें',
        'instructions_step2': 'वीडियो या ऑडियो फ़ाइल अपलोड करें',
        'instructions_step3': 'शुरू करने के लिए ट्रांसक्राइब पर क्लिक करें',
        'instructions_step4': 'अपने पसंदीदा प्रारूप में परिणाम डाउनलोड करें',
        'processing_locked': 'दूसरा सत्र वर्तमान में प्रसंस्करण कर रहा है। कृपया प्रतीक्षा करें और पुनः प्रयास करें।',
        'model_tiny_desc': 'सबसे तेज़ मॉडल लेकिन सबसे कम सटीकता के साथ',
        'model_base_desc': 'बुनियादी सटीकता के साथ तेज़ मॉडल',
        'model_small_desc': 'गति और सटीकता का संतुलन',
        'model_medium_desc': 'धीमी गति के साथ उच्च सटीकता (डिफ़ॉल्ट)',
        'model_large_desc': 'सर्वोच्च सटीकता, पूर्ण बहुभाषी समर्थन (large-v3, सबसे धीमा)',
        'update_available_message': '{model} मॉडल का नया संस्करण उपलब्ध है। क्या आप अपडेट करना चाहते हैं?',
        'update_yes': 'अपडेट करें',
        'update_no': 'छोड़ें',
        'downloading': 'अपडेट डाउनलोड हो रहा है...',
        'update_complete': 'मॉडल सफलतापूर्वक अपडेट हो गया',
        'checking_updates': 'मॉडल अपडेट की जाँच हो रही है...',
        'tab_file': 'वीडियो/ऑडियो ट्रांसक्रिप्शन',
        'tab_realtime': 'रीयल-टाइम ट्रांसक्रिप्शन (experimental)',
        'realtime_start': 'प्रारंभ',
        'realtime_pause': 'रोकें',
        'realtime_resume': 'पुनः प्रारंभ',
        'realtime_stop': 'बंद करें',
        'realtime_state_stopped': 'रुका हुआ',
        'realtime_state_starting': 'प्रारंभ हो रहा है…',
        'realtime_state_running': 'रिकॉर्डिंग…',
        'realtime_state_paused': 'रुका हुआ',
        'realtime_state_stopping': 'रुक रहा है…',
        'realtime_state_error': 'त्रुटि',
        'realtime_transcript_label': 'ट्रांसक्रिप्ट (नवीनतम सबसे नीचे)',
        'realtime_no_audio': 'अभी तक कोई ऑडियो रिकॉर्ड नहीं हुआ',
        'realtime_settings': 'रीयल-टाइम सेटिंग्स',
        'realtime_vad_kind': 'ध्वनि पहचान विधि',
        'realtime_vad_volume_label': 'वॉल्यूम सीमा (हल्का)',
        'realtime_vad_silero_label': 'Silero VAD (ONNX, उच्च सटीकता)',
        'realtime_volume_threshold': 'वॉल्यूम सीमा (dBFS)',
        'realtime_input_device': 'इनपुट डिवाइस',
        'realtime_input_device_default': 'सिस्टम डिफ़ॉल्ट',
        'realtime_download_wav': 'रिकॉर्डिंग डाउनलोड करें (WAV)',
        'realtime_copy_clipboard': 'ट्रांसक्रिप्ट क्लिपबोर्ड पर कॉपी करें',
        'realtime_clear': 'ट्रांसक्रिप्ट साफ़ करें',
        'realtime_mic_permission_help': 'सिस्टम सेटिंग्स → गोपनीयता और सुरक्षा → माइक्रोफ़ोन में पहुँच दें, फिर MacScribe को पुनः प्रारंभ करें।',
        'realtime_locked_help': 'किसी अन्य टैब में फ़ाइल ट्रांसक्रिप्शन चल रहा है। रीयल-टाइम मोड शुरू करने से पहले उसे रोकें।',
        'realtime_low_input_warning': 'माइक्रोफ़ोन इनपुट स्तर बहुत कम है। सिस्टम सेटिंग्स → ध्वनि → इनपुट में इनपुट वॉल्यूम बढ़ाएँ, या सही माइक्रोफ़ोन चुनें।',
    },
}


def get_translation(key: str, language: str = 'en') -> str:
    """Get translated string.

    Args:
        key: Translation key.
        language: Language code.

    Returns:
        Translated string, or key if not found.
    """
    return TRANSLATIONS.get(language, {}).get(key, key)