"""Tests for utility functions."""

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from macscribe.utils import (
    format_file_size,
    validate_file_path,
    get_file_hash,
    find_files_by_extension,
    sanitize_filename,
    estimate_processing_time,
    create_output_filename,
    is_ffmpeg_available,
    get_system_info
)


def test_format_file_size():
    """Test file size formatting."""
    # Bytes
    assert format_file_size(0) == '0.0 B'
    assert format_file_size(512) == '512.0 B'
    assert format_file_size(1023) == '1023.0 B'

    # Kilobytes
    assert format_file_size(1024) == '1.0 KB'
    assert format_file_size(1536) == '1.5 KB'
    assert format_file_size(10240) == '10.0 KB'

    # Megabytes
    assert format_file_size(1024 * 1024) == '1.0 MB'
    assert format_file_size(int(1024 * 1024 * 5.5)) == '5.5 MB'

    # Gigabytes
    assert format_file_size(1024 * 1024 * 1024) == '1.0 GB'
    assert format_file_size(int(1024 * 1024 * 1024 * 2.5)) == '2.5 GB'

    # Terabytes
    assert format_file_size(1024 * 1024 * 1024 * 1024) == '1.0 TB'


def test_validate_file_path():
    """Test file path validation."""
    # Create a temporary file
    with tempfile.NamedTemporaryFile(suffix='.txt') as tmp:
        valid_path = Path(tmp.name)

        # Valid file
        result = validate_file_path(valid_path, must_exist=True)
        assert result == valid_path

        # String path
        result = validate_file_path(str(valid_path), must_exist=True)
        assert result == valid_path

        # Non-existent file with must_exist=False
        invalid_path = Path('/nonexistent/file.txt')
        result = validate_file_path(invalid_path, must_exist=False)
        assert result == invalid_path

        # Non-existent file with must_exist=True
        with pytest.raises(FileNotFoundError):
            validate_file_path(invalid_path, must_exist=True)


def test_get_file_hash():
    """Test file hash calculation."""
    # Create a temporary file with known content
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as tmp:
        tmp.write('Hello, World!')
        tmp_path = Path(tmp.name)

    try:
        # Test MD5 hash
        hash_md5 = get_file_hash(tmp_path, 'md5')
        assert len(hash_md5) == 32  # MD5 produces 32 hex characters

        # Test SHA256 hash
        hash_sha256 = get_file_hash(tmp_path, 'sha256')
        assert len(hash_sha256) == 64  # SHA256 produces 64 hex characters

        # Same content should produce same hash
        hash_md5_2 = get_file_hash(tmp_path, 'md5')
        assert hash_md5 == hash_md5_2

    finally:
        tmp_path.unlink()


def test_find_files_by_extension():
    """Test finding files by extension."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create test files
        (tmpdir / 'file1.txt').touch()
        (tmpdir / 'file2.txt').touch()
        (tmpdir / 'file3.mp4').touch()
        (tmpdir / 'file4.mp3').touch()

        # Create subdirectory with files
        subdir = tmpdir / 'subdir'
        subdir.mkdir()
        (subdir / 'file5.txt').touch()
        (subdir / 'file6.mp4').touch()

        # Find txt files (recursive)
        txt_files = find_files_by_extension(tmpdir, ['.txt'], recursive=True)
        assert len(txt_files) == 3

        # Find txt files (non-recursive)
        txt_files_flat = find_files_by_extension(tmpdir, ['.txt'], recursive=False)
        assert len(txt_files_flat) == 2

        # Find multiple extensions
        media_files = find_files_by_extension(tmpdir, ['.mp4', '.mp3'], recursive=True)
        assert len(media_files) == 3

        # Non-existent directory
        result = find_files_by_extension(Path('/nonexistent'), ['.txt'])
        assert result == []


def test_sanitize_filename():
    """Test filename sanitization."""
    # Normal filenames
    assert sanitize_filename('normal_file.txt') == 'normal_file.txt'
    assert sanitize_filename('file-name-123.mp4') == 'file-name-123.mp4'

    # Invalid characters
    assert sanitize_filename('file/name.txt') == 'file_name.txt'
    assert sanitize_filename('file\\name.txt') == 'file_name.txt'
    assert sanitize_filename('file:name.txt') == 'file_name.txt'
    assert sanitize_filename('file*name.txt') == 'file_name.txt'
    assert sanitize_filename('file?name.txt') == 'file_name.txt'
    assert sanitize_filename('file<>name.txt') == 'file__name.txt'
    assert sanitize_filename('file|name.txt') == 'file_name.txt'
    assert sanitize_filename('file"name.txt') == 'file_name.txt'

    # Empty or whitespace
    assert sanitize_filename('') == 'unnamed'
    assert sanitize_filename('   ') == 'unnamed'

    # Leading/trailing dots and spaces
    assert sanitize_filename('  file.txt  ') == 'file.txt'
    assert sanitize_filename('..file.txt..') == 'file.txt'

    # Custom replacement
    assert sanitize_filename('file/name.txt', replacement='-') == 'file-name.txt'


def test_estimate_processing_time():
    """Test processing time estimation."""
    # Test different models
    assert estimate_processing_time(100, 'tiny') == 10.0  # 100 * 0.1
    assert estimate_processing_time(100, 'base') == 15.0  # 100 * 0.15
    assert estimate_processing_time(100, 'small') == 25.0  # 100 * 0.25
    assert estimate_processing_time(100, 'medium') == 50.0  # 100 * 0.5
    assert estimate_processing_time(100, 'large') == 100.0  # 100 * 1.0

    # Unknown model defaults to 'small' multiplier
    assert estimate_processing_time(100, 'unknown') == 25.0

    # Different durations
    assert estimate_processing_time(60, 'small') == 15.0
    assert estimate_processing_time(3600, 'tiny') == 360.0  # 1 hour


def test_create_output_filename():
    """Test output filename creation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_path = Path('video.mp4')

        # Basic filename
        output = create_output_filename(input_path, '.txt', tmpdir, timestamp=False)
        assert output.parent == tmpdir
        assert output.stem == 'video'
        assert output.suffix == '.txt'

        # Create the file to test conflict resolution
        output.touch()

        # Conflict resolution
        output2 = create_output_filename(input_path, '.txt', tmpdir, timestamp=False)
        assert output2.stem == 'video_1'

        # With timestamp (simplified test without mocking)
        output3 = create_output_filename(input_path, '.txt', tmpdir, timestamp=True)
        # Just check that timestamp was added (format will vary)
        assert len(output3.stem) > len('video')  # Should have timestamp appended


def test_is_ffmpeg_available():
    """Test ffmpeg availability check."""
    with patch('macscribe.utils.subprocess.run') as mock_run:
        # ffmpeg is available
        mock_run.return_value = MagicMock()
        assert is_ffmpeg_available() is True

        # ffmpeg is not available
        mock_run.side_effect = FileNotFoundError()
        assert is_ffmpeg_available() is False

        # ffmpeg returns error
        from subprocess import CalledProcessError
        mock_run.side_effect = CalledProcessError(1, 'ffmpeg')
        assert is_ffmpeg_available() is False


def test_get_system_info():
    """Test system information retrieval."""
    info = get_system_info()

    # Check required keys
    assert 'platform' in info
    assert 'platform_version' in info
    assert 'platform_machine' in info
    assert 'python_version' in info
    assert 'ffmpeg_available' in info

    # Platform-specific checks
    import platform
    if platform.system() == 'Darwin':
        assert 'cpu' in info
        assert 'is_apple_silicon' in info

    # Check types
    assert isinstance(info['platform'], str)
    assert isinstance(info['python_version'], str)
    assert isinstance(info['ffmpeg_available'], bool)