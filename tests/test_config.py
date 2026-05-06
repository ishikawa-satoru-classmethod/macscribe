"""Tests for configuration management."""

import tempfile
from pathlib import Path

import pytest

from macscribe.config import (
    TranscriberConfig,
    UIConfig,
    AppConfig,
    get_translation
)


def test_transcriber_config_defaults():
    """Test TranscriberConfig default values."""
    config = TranscriberConfig()

    assert config.model == 'small'
    assert config.language is None
    assert config.output_formats == ['txt']
    assert config.output_dir == Path('./output')
    assert config.verbose is False
    assert config.temp_dir is None


def test_transcriber_config_validation():
    """Test TranscriberConfig validation."""
    # Valid config
    config = TranscriberConfig(
        model='medium',
        language='ja',
        output_formats=['txt', 'srt'],
        verbose=True
    )
    assert config.model == 'medium'
    assert config.language == 'ja'

    # Invalid model
    with pytest.raises(ValueError):
        TranscriberConfig(model='invalid_model')

    # Invalid format
    with pytest.raises(ValueError):
        TranscriberConfig(output_formats=['txt', 'invalid'])

    # Invalid language code length
    with pytest.raises(ValueError):
        TranscriberConfig(language='english')


def test_ui_config():
    """Test UIConfig."""
    config = UIConfig()

    assert config.language == 'en'
    assert config.theme == 'light'
    assert config.max_upload_size_mb == 20480

    # Test custom values
    config = UIConfig(language='ja', theme='dark')
    assert config.language == 'ja'
    assert config.theme == 'dark'

    # Invalid UI language
    with pytest.raises(ValueError):
        UIConfig(language='invalid')


def test_app_config():
    """Test AppConfig."""
    config = AppConfig()

    assert isinstance(config.transcriber, TranscriberConfig)
    assert isinstance(config.ui, UIConfig)
    assert config.transcriber.model == 'small'
    assert config.ui.language == 'en'


def test_config_save_load():
    """Test saving and loading configuration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / 'config.toml'

        # Create and save config
        original_config = AppConfig(
            transcriber=TranscriberConfig(
                model='large',
                language='fr',
                output_formats=['json', 'vtt'],
                verbose=True
            ),
            ui=UIConfig(language='ja')
        )
        original_config.save_to_file(config_path)

        # Load config
        loaded_config = AppConfig.load_from_file(config_path)

        assert loaded_config.transcriber.model == 'large'
        assert loaded_config.transcriber.language == 'fr'
        assert loaded_config.transcriber.output_formats == ['json', 'vtt']
        assert loaded_config.transcriber.verbose is True
        assert loaded_config.ui.language == 'ja'


def test_config_merge_cli_args():
    """Test merging configuration with CLI arguments."""
    base_config = AppConfig(
        transcriber=TranscriberConfig(
            model='small',
            language='en',
            output_formats=['txt']
        )
    )

    # Merge with CLI args
    merged = base_config.merge_with_cli_args(
        model='large',
        language='ja',
        formats=('srt', 'vtt'),
        verbose=True
    )

    assert merged.transcriber.model == 'large'
    assert merged.transcriber.language == 'ja'
    assert merged.transcriber.output_formats == ['srt', 'vtt']
    assert merged.transcriber.verbose is True


def test_translations():
    """Test translation functions."""
    # English translations
    assert get_translation('app_title', 'en') == 'Video and audio transcription tool'
    assert get_translation('transcribe_button', 'en') == 'Transcribe'

    # Japanese translations
    assert get_translation('app_title', 'ja') == '動画・音声文字起こしツール'
    assert get_translation('transcribe_button', 'ja') == '文字起こし開始'

    # Indonesian translations
    assert get_translation('app_title', 'id') == 'Alat transkripsi video dan audio'
    assert get_translation('transcribe_button', 'id') == 'Transkripsi'

    # Hindi translations
    assert get_translation('app_title', 'hi') == 'वीडियो और ऑडियो ट्रांसक्रिप्शन टूल'
    assert get_translation('transcribe_button', 'hi') == 'ट्रांसक्राइब करें'

    # Non-existent key returns key
    assert get_translation('non_existent_key', 'en') == 'non_existent_key'

    # Non-existent language returns key
    assert get_translation('app_title', 'invalid') == 'app_title'


# ---------------------------------------------------------------------------
# Regression tests — pin behaviors introduced/preserved by /simplify (2026-04-28).
# ---------------------------------------------------------------------------


def test_validate_formats_accepts_all_canonical_formats():
    """Every format in formatters.VALID_FORMATS is accepted by TranscriberConfig."""
    from macscribe.formatters import VALID_FORMATS

    assert VALID_FORMATS  # canary: must be non-empty
    for fmt in VALID_FORMATS:
        config = TranscriberConfig(output_formats=[fmt])
        assert config.output_formats == [fmt]


def test_validate_ui_language_accepts_all_translations_keys():
    """Every key in TRANSLATIONS is accepted as a UIConfig language."""
    from macscribe.config import TRANSLATIONS

    assert TRANSLATIONS  # canary
    for lang in TRANSLATIONS:
        config = UIConfig(language=lang)
        assert config.language == lang


def test_validate_ui_language_rejects_unknown():
    """UI language outside TRANSLATIONS raises."""
    with pytest.raises(ValueError):
        UIConfig(language='xx')


def test_save_to_file_serializes_path_objects():
    """save_to_file → load_from_file round-trips Path values via model_dump(mode='json')."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / 'config.toml'
        output_dir = Path(tmpdir) / 'output'
        temp_dir = Path(tmpdir) / 'temp'

        original = AppConfig(
            transcriber=TranscriberConfig(
                output_dir=output_dir,
                temp_dir=temp_dir,
            )
        )
        original.save_to_file(config_path)
        loaded = AppConfig.load_from_file(config_path)

        assert loaded.transcriber.output_dir == output_dir
        assert loaded.transcriber.temp_dir == temp_dir


def test_load_from_file_chains_exception_cause():
    """Malformed TOML surfaces as ValueError with __cause__ set."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / 'broken.toml'
        config_path.write_text('this is not [valid toml = ')

        try:
            AppConfig.load_from_file(config_path)
        except ValueError as e:
            assert e.__cause__ is not None
        else:
            pytest.fail('Expected ValueError was not raised')