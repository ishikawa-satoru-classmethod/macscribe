"""Tests for model management."""

import numpy as np
import pytest
from unittest.mock import Mock, patch

from macscribe.core.models import (
    ModelInfo,
    ModelManager,
    MODELS,
    DEFAULT_MODEL
)


def test_model_info():
    """Test ModelInfo dataclass."""
    model_info = ModelInfo(
        name='test',
        hf_repo='test-repo',
        size_mb=100,
        description='Test model',
        relative_speed='Fast',
        accuracy='Good'
    )

    assert model_info.name == 'test'
    assert model_info.hf_repo == 'test-repo'
    assert model_info.size_mb == 100
    assert model_info.description == 'Test model'
    assert model_info.relative_speed == 'Fast'
    assert model_info.accuracy == 'Good'


def test_available_models():
    """Test that all expected models are available."""
    expected_models = ['tiny', 'base', 'small', 'medium', 'large']

    for model_name in expected_models:
        assert model_name in MODELS
        model_info = MODELS[model_name]
        assert isinstance(model_info, ModelInfo)
        assert model_info.name == model_name
        assert model_info.hf_repo.startswith('mlx-community/')
        assert model_info.size_mb > 0


def test_default_model():
    """Test default model setting."""
    assert DEFAULT_MODEL == 'medium'
    assert DEFAULT_MODEL in MODELS


def test_model_manager_initialization():
    """Test ModelManager initialization."""
    manager = ModelManager()

    assert manager.cache_dir is None

    # Test with custom cache dir
    from pathlib import Path
    cache_dir = Path('/tmp/test_cache')
    manager_with_cache = ModelManager(cache_dir=cache_dir)
    assert manager_with_cache.cache_dir == cache_dir


def test_model_manager_get_available_models():
    """Test getting available models."""
    manager = ModelManager()
    models = manager.get_available_models()

    assert models == MODELS
    # Ensure it's a copy, not the original
    models['test'] = None
    assert 'test' not in MODELS


def test_model_manager_is_valid_model():
    """Test model validation."""
    manager = ModelManager()

    # Valid models
    assert manager.is_valid_model('tiny')
    assert manager.is_valid_model('small')
    assert manager.is_valid_model('medium')
    assert manager.is_valid_model('large')

    # Invalid models
    assert not manager.is_valid_model('invalid')
    assert not manager.is_valid_model('')
    assert not manager.is_valid_model('SMALL')  # Case sensitive


def test_model_manager_get_model_info():
    """Test getting specific model info."""
    manager = ModelManager()

    # Valid model
    info = manager.get_model_info('small')
    assert info is not None
    assert info.name == 'small'
    assert info == MODELS['small']

    # Invalid model
    info = manager.get_model_info('invalid')
    assert info is None


def test_model_manager_transcribe():
    """Test transcribe method."""
    manager = ModelManager(auto_update=False)

    with patch('macscribe.core.models.mlx_whisper.transcribe') as mock_transcribe:
        mock_result = {
            'text': 'Test transcription',
            'language': 'en'
        }
        mock_transcribe.return_value = mock_result

        # Transcribe with default model
        result = manager.transcribe('/path/to/audio.wav')

        assert mock_transcribe.called
        call_args = mock_transcribe.call_args
        assert call_args[0][0] == '/path/to/audio.wav'
        assert call_args[1]['path_or_hf_repo'] == MODELS[DEFAULT_MODEL].hf_repo
        assert result == mock_result

        # Transcribe with specific model and language
        mock_transcribe.reset_mock()
        result = manager.transcribe(
            '/path/to/audio.wav',
            model_name='small',
            language='ja'
        )

        call_args = mock_transcribe.call_args
        assert call_args[1]['path_or_hf_repo'] == MODELS['small'].hf_repo
        assert call_args[1]['language'] == 'ja'


def test_model_manager_transcribe_invalid_model():
    """Test transcribe with invalid model raises error."""
    manager = ModelManager(auto_update=False)

    with pytest.raises(ValueError, match='Invalid model name: invalid'):
        manager.transcribe('/path/to/audio.wav', model_name='invalid')


def test_model_manager_transcribe_error_handling():
    """Test error handling in transcribe method."""
    manager = ModelManager(auto_update=False)

    with patch('macscribe.core.models.mlx_whisper.transcribe') as mock_transcribe:
        # Test out of memory error
        mock_transcribe.side_effect = Exception('Out of memory')

        with pytest.raises(RuntimeError, match='Out of memory error'):
            manager.transcribe('/path/to/audio.wav')

        # Test model not found error
        mock_transcribe.side_effect = Exception('Model not found')

        with pytest.raises(RuntimeError, match='Model download failed'):
            manager.transcribe('/path/to/audio.wav')

        # Test generic error
        mock_transcribe.side_effect = Exception('Generic error')

        with pytest.raises(RuntimeError, match='Transcription failed: Generic error'):
            manager.transcribe('/path/to/audio.wav')


# ---------------------------------------------------------------------------
# Regression tests — pin behaviors introduced/preserved by /simplify (2026-04-28).
# Adding new behavior here is a deliberate change; expect these to fail as a tripwire.
# ---------------------------------------------------------------------------


def test_download_update_invalid_model_returns_false():
    """Invalid model short-circuits before snapshot_download."""
    manager = ModelManager(auto_update=False)

    with patch('macscribe.core.models.snapshot_download') as mock_dl:
        result = manager.download_update('invalid')

    assert result is False
    mock_dl.assert_not_called()


def test_download_update_success_invalidates_cache():
    """Successful download clears the cached local commit for the repo."""
    manager = ModelManager(auto_update=False)
    hf_repo = MODELS['small'].hf_repo
    manager._local_commit_cache[hf_repo] = 'old-hash'

    with patch('macscribe.core.models.snapshot_download') as mock_dl:
        mock_dl.return_value = '/path/to/model'
        result = manager.download_update('small')

    assert result is True
    assert hf_repo not in manager._local_commit_cache
    mock_dl.assert_called_once()


def test_download_update_failure_returns_false():
    """Failure to download surfaces as False (was always True pre-/simplify)."""
    manager = ModelManager(auto_update=False)

    with patch(
        'macscribe.core.models.snapshot_download',
        side_effect=RuntimeError('download failed'),
    ):
        result = manager.download_update('small')

    assert result is False


def test_check_and_update_model_runs_once_per_instance():
    """Repeated checks for the same model hit the network at most once."""
    manager = ModelManager(auto_update=False)

    with patch.object(
        manager, 'check_for_update', return_value=(False, None, None)
    ) as mock_check:
        manager._check_and_update_model('small')
        manager._check_and_update_model('small')

    assert mock_check.call_count == 1


def test_check_and_update_model_per_model_independent():
    """Memoization is per-model, not global."""
    manager = ModelManager(auto_update=False)

    with patch.object(
        manager, 'check_for_update', return_value=(False, None, None)
    ) as mock_check:
        manager._check_and_update_model('small')
        manager._check_and_update_model('medium')

    assert mock_check.call_count == 2


def test_local_commit_cache_avoids_repeat_scans():
    """scan_cache_dir runs at most once per (instance, repo)."""
    manager = ModelManager(auto_update=False)

    with patch('macscribe.core.models.scan_cache_dir') as mock_scan:
        mock_scan.return_value = Mock(repos=[])
        manager._get_local_model_commit('mlx-community/whisper-small-mlx-8bit')
        manager._get_local_model_commit('mlx-community/whisper-small-mlx-8bit')

    assert mock_scan.call_count == 1


def test_transcribe_preserves_exception_cause():
    """RuntimeError raised by transcribe chains the original exception."""
    manager = ModelManager(auto_update=False)
    original = Exception('Generic error')

    with patch('macscribe.core.models.mlx_whisper.transcribe', side_effect=original):
        try:
            manager.transcribe('/path/to/audio.wav')
        except RuntimeError as e:
            assert e.__cause__ is original
        else:
            pytest.fail('Expected RuntimeError was not raised')


def test_transcribe_array_passes_numpy_directly():
    """transcribe_array forwards a 1-D float32 array to mlx_whisper.transcribe."""
    manager = ModelManager(auto_update=False)
    audio = np.zeros(16000, dtype=np.float32)

    with patch('macscribe.core.models.mlx_whisper.transcribe') as mock_t:
        mock_t.return_value = {'text': 'ok', 'language': 'en'}
        result = manager.transcribe_array(audio, model_name='small', language='ja')

    assert result['text'] == 'ok'
    call_args = mock_t.call_args
    # First positional arg is the numpy array itself, not a path.
    assert call_args[0][0] is audio
    assert call_args[1]['path_or_hf_repo'] == MODELS['small'].hf_repo
    assert call_args[1]['language'] == 'ja'


def test_transcribe_array_coerces_dtype_to_float32():
    """A non-float32 array is upcast before being handed to mlx_whisper."""
    manager = ModelManager(auto_update=False)
    audio = np.zeros(8000, dtype=np.float64)

    with patch('macscribe.core.models.mlx_whisper.transcribe') as mock_t:
        mock_t.return_value = {'text': '', 'language': 'en'}
        manager.transcribe_array(audio)

    forwarded = mock_t.call_args[0][0]
    assert forwarded.dtype == np.float32


def test_transcribe_array_rejects_multichannel_audio():
    """Stereo (or any non-1-D) input raises ValueError before invoking the model."""
    manager = ModelManager(auto_update=False)
    stereo = np.zeros((16000, 2), dtype=np.float32)

    with patch('macscribe.core.models.mlx_whisper.transcribe') as mock_t:
        with pytest.raises(ValueError, match='1-D mono audio'):
            manager.transcribe_array(stereo)
        mock_t.assert_not_called()
