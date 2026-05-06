"""Tests for audio processing functionality."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest

from macscribe.core.audio import AudioProcessor


def test_audio_processor_initialization():
    """Test AudioProcessor initialization."""
    # Default initialization
    processor = AudioProcessor()
    assert processor.temp_dir is None
    assert processor.temp_files == []

    # With custom temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_path = Path(tmpdir)
        processor = AudioProcessor(temp_dir=temp_path)
        assert processor.temp_dir == temp_path
        assert processor.temp_files == []


def test_supported_video_formats():
    """Test video format support."""
    processor = AudioProcessor()

    video_extensions = ['.mp4', '.mov', '.avi', '.mkv', '.webm']

    for ext in video_extensions:
        test_path = Path(f'test{ext}')
        assert processor.is_video_file(test_path) is True
        assert processor.is_supported_format(test_path) is True

    # Test case insensitive
    assert processor.is_video_file(Path('test.MP4')) is True
    assert processor.is_video_file(Path('test.MOV')) is True


def test_supported_audio_formats():
    """Test audio format support."""
    processor = AudioProcessor()

    audio_extensions = ['.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg', '.wma']

    for ext in audio_extensions:
        test_path = Path(f'test{ext}')
        assert processor.is_video_file(test_path) is False
        assert processor.is_supported_format(test_path) is True

    # Test case insensitive
    assert processor.is_supported_format(Path('test.MP3')) is True
    assert processor.is_supported_format(Path('test.WAV')) is True


def test_unsupported_formats():
    """Test unsupported format detection."""
    processor = AudioProcessor()

    unsupported = ['.txt', '.pdf', '.doc', '.jpg', '.png', '.zip']

    for ext in unsupported:
        test_path = Path(f'test{ext}')
        assert processor.is_supported_format(test_path) is False


def test_extract_audio_video_file():
    """Test extracting audio from video file."""
    processor = AudioProcessor()

    with patch('macscribe.core.audio.ffmpeg') as mock_ffmpeg:
        # Mock the ffmpeg chain
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_overwrite = MagicMock()

        mock_ffmpeg.input.return_value = mock_input
        mock_input.output.return_value = mock_output
        mock_output.overwrite_output.return_value = mock_overwrite

        # Mock tempfile creation
        with patch('macscribe.core.audio.tempfile.NamedTemporaryFile') as mock_temp:
            mock_temp_file = MagicMock()
            mock_temp_file.name = '/tmp/test_audio.wav'
            mock_temp.return_value = mock_temp_file

            # Extract audio from video
            input_path = Path('test_video.mp4')
            result = processor.extract_audio(input_path)

            # Verify ffmpeg was called correctly
            mock_ffmpeg.input.assert_called_once_with(str(input_path))
            mock_input.output.assert_called_once()

            # Check output parameters
            output_call_args = mock_input.output.call_args
            assert output_call_args[0][0] == '/tmp/test_audio.wav'
            assert output_call_args[1]['acodec'] == 'pcm_s16le'
            assert output_call_args[1]['ac'] == 1
            assert output_call_args[1]['ar'] == '16k'

            # Verify run was called
            mock_overwrite.run.assert_called_once()

            # Check return value
            assert result == Path('/tmp/test_audio.wav')

            # Check temp file was added to tracking
            assert Path('/tmp/test_audio.wav') in processor.temp_files


def test_extract_audio_audio_file_conversion():
    """Test converting audio file to WAV format."""
    processor = AudioProcessor()

    with patch('macscribe.core.audio.ffmpeg') as mock_ffmpeg:
        # Mock the ffmpeg chain
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_overwrite = MagicMock()

        mock_ffmpeg.input.return_value = mock_input
        mock_input.output.return_value = mock_output
        mock_output.overwrite_output.return_value = mock_overwrite

        # Mock tempfile creation
        with patch('macscribe.core.audio.tempfile.NamedTemporaryFile') as mock_temp:
            mock_temp_file = MagicMock()
            mock_temp_file.name = '/tmp/test_audio.wav'
            mock_temp.return_value = mock_temp_file

            # Extract/convert audio from MP3
            input_path = Path('test_audio.mp3')
            result = processor.extract_audio(input_path)

            # Verify ffmpeg was called
            mock_ffmpeg.input.assert_called_once_with(str(input_path))
            mock_overwrite.run.assert_called_once()

            assert result == Path('/tmp/test_audio.wav')


def test_extract_audio_error_handling():
    """Test error handling in audio extraction."""
    processor = AudioProcessor()

    with patch('macscribe.core.audio.ffmpeg') as mock_ffmpeg:
        # Mock ffmpeg to raise an error
        mock_ffmpeg.input.side_effect = Exception('FFmpeg error')

        with pytest.raises(RuntimeError, match='Failed to extract audio'):
            processor.extract_audio(Path('test.mp4'))


def test_get_audio_duration():
    """Test getting audio duration."""
    processor = AudioProcessor()

    with patch('macscribe.core.audio.ffmpeg.probe') as mock_probe:
        # Mock probe result
        mock_probe.return_value = {
            'format': {
                'duration': '123.456'
            }
        }

        duration = processor.get_audio_duration(Path('test.wav'))
        assert duration == 123.456

        # Test with missing duration
        mock_probe.return_value = {'format': {}}
        duration = processor.get_audio_duration(Path('test.wav'))
        assert duration == 0.0

        # Test with error
        mock_probe.side_effect = Exception('Probe error')
        duration = processor.get_audio_duration(Path('test.wav'))
        assert duration == 0.0


def test_cleanup_temp_files():
    """Test temporary file cleanup."""
    processor = AudioProcessor()

    # Create mock temp files
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp1:
        temp_file1 = Path(tmp1.name)

    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp2:
        temp_file2 = Path(tmp2.name)

    # Add files to processor
    processor.temp_files = [temp_file1, temp_file2]

    # Ensure files exist
    assert temp_file1.exists()
    assert temp_file2.exists()

    # Clean up
    processor.cleanup_temp_files()

    # Files should be deleted
    assert not temp_file1.exists()
    assert not temp_file2.exists()
    assert processor.temp_files == []


def test_cleanup_temp_files_error_handling():
    """Test cleanup handles errors gracefully."""
    processor = AudioProcessor()

    # Add non-existent file
    processor.temp_files = [Path('/nonexistent/file.wav')]

    # Should not raise error
    processor.cleanup_temp_files()
    assert processor.temp_files == []


def test_create_temp_file():
    """Test temporary file creation."""
    processor = AudioProcessor()

    # Default temp directory
    temp_file = processor._create_temp_file('.wav')
    assert temp_file.exists()
    assert temp_file.suffix == '.wav'
    assert temp_file in processor.temp_files

    # Clean up
    temp_file.unlink()

    # Custom temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        processor = AudioProcessor(temp_dir=Path(tmpdir))
        temp_file = processor._create_temp_file('.wav')

        assert temp_file.exists()
        assert temp_file.parent == Path(tmpdir)
        assert temp_file in processor.temp_files

        # Clean up
        temp_file.unlink()


def test_validate_input_file():
    """Test input file validation."""
    processor = AudioProcessor()

    # Create a temporary file for testing
    with tempfile.NamedTemporaryFile(suffix='.mp4') as tmp:
        valid_path = Path(tmp.name)

        # Valid file
        processor._validate_input_file(valid_path)  # Should not raise

        # Non-existent file
        invalid_path = Path('/nonexistent/file.mp4')
        with pytest.raises(FileNotFoundError):
            processor._validate_input_file(invalid_path)

        # Unsupported format
        with tempfile.NamedTemporaryFile(suffix='.txt') as txt_tmp:
            unsupported_path = Path(txt_tmp.name)
            with pytest.raises(ValueError, match='Unsupported file format'):
                processor._validate_input_file(unsupported_path)