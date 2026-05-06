"""Utility functions for macscribe."""

import hashlib
import logging
from pathlib import Path
from typing import List, Optional, Union

from rich.logging import RichHandler


def setup_logging(level: str = 'INFO', log_file: Optional[Path] = None) -> None:
    """Set up logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional path to log file.
    """
    handlers = [RichHandler(rich_tracebacks=True)]

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(message)s',
        handlers=handlers
    )


def validate_file_path(path: Union[str, Path], must_exist: bool = True) -> Path:
    """Validate and convert file path.

    Args:
        path: Path to validate.
        must_exist: If True, check that file exists.

    Returns:
        Validated Path object.

    Raises:
        FileNotFoundError: If file doesn't exist and must_exist is True.
        ValueError: If path is invalid.
    """
    try:
        path = Path(path)
    except Exception as e:
        raise ValueError(f"Invalid path: {e}")

    if must_exist and not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return path


def get_file_hash(file_path: Path, algorithm: str = 'md5') -> str:
    """Calculate file hash.

    Args:
        file_path: Path to file.
        algorithm: Hash algorithm to use.

    Returns:
        Hex digest of file hash.
    """
    hash_func = hashlib.new(algorithm)

    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hash_func.update(chunk)

    return hash_func.hexdigest()


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format.

    Args:
        size_bytes: Size in bytes.

    Returns:
        Formatted size string (e.g., "1.5 MB").
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0

    return f"{size_bytes:.1f} PB"


def find_files_by_extension(
    directory: Path,
    extensions: List[str],
    recursive: bool = True
) -> List[Path]:
    """Find files with specific extensions in directory.

    Args:
        directory: Directory to search.
        extensions: List of file extensions (with dots, e.g., ['.mp4', '.mp3']).
        recursive: Search subdirectories if True.

    Returns:
        List of matching file paths.
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    files = []
    pattern = '**/*' if recursive else '*'

    for ext in extensions:
        files.extend(directory.glob(f"{pattern}{ext}"))

    return sorted(files)


def sanitize_filename(filename: str, replacement: str = '_') -> str:
    """Sanitize filename by replacing invalid characters.

    Args:
        filename: Original filename.
        replacement: Character to replace invalid chars with.

    Returns:
        Sanitized filename.
    """
    # Characters that are invalid in filenames
    invalid_chars = '<>:"/\\|?*'

    for char in invalid_chars:
        filename = filename.replace(char, replacement)

    # Remove leading/trailing dots and spaces
    filename = filename.strip('. ')

    # Ensure filename is not empty
    if not filename:
        filename = 'unnamed'

    return filename


def estimate_processing_time(
    duration_seconds: float,
    model_name: str = 'small'
) -> float:
    """Estimate transcription processing time.

    Very rough estimate based on model size and duration.

    Args:
        duration_seconds: Duration of audio in seconds.
        model_name: Name of the model.

    Returns:
        Estimated processing time in seconds.
    """
    # Rough speed multipliers (actual speed depends on hardware)
    speed_multipliers = {
        'tiny': 0.1,
        'base': 0.15,
        'small': 0.25,
        'medium': 0.5,
        'large': 1.0,
    }

    multiplier = speed_multipliers.get(model_name, 0.25)
    return duration_seconds * multiplier


def create_output_filename(
    input_path: Path,
    format_extension: str,
    output_dir: Path,
    timestamp: bool = False
) -> Path:
    """Create output filename based on input and format.

    Args:
        input_path: Input file path.
        format_extension: Output format extension (e.g., '.txt').
        output_dir: Output directory.
        timestamp: Add timestamp to filename if True.

    Returns:
        Output file path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = input_path.stem

    if timestamp:
        from datetime import datetime
        timestamp_str = datetime.now().strftime('_%Y%m%d_%H%M%S')
        base_name = f"{base_name}{timestamp_str}"

    output_path = output_dir / f"{base_name}{format_extension}"

    # Handle file conflicts
    counter = 1
    while output_path.exists():
        output_path = output_dir / f"{base_name}_{counter}{format_extension}"
        counter += 1

    return output_path


def is_ffmpeg_available() -> bool:
    """Check if ffmpeg is available in the system.

    Returns:
        True if ffmpeg is available, False otherwise.
    """
    import subprocess

    try:
        subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            check=True
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def get_system_info() -> dict:
    """Get system information for debugging.

    Returns:
        Dictionary with system information.
    """
    import platform
    import subprocess

    info = {
        'platform': platform.system(),
        'platform_version': platform.version(),
        'platform_machine': platform.machine(),
        'python_version': platform.python_version(),
        'ffmpeg_available': is_ffmpeg_available(),
    }

    # Check for Apple Silicon
    if platform.system() == 'Darwin':
        try:
            result = subprocess.run(
                ['sysctl', '-n', 'machdep.cpu.brand_string'],
                capture_output=True,
                text=True
            )
            info['cpu'] = result.stdout.strip()
            info['is_apple_silicon'] = 'Apple' in result.stdout
        except Exception:
            info['cpu'] = 'Unknown'
            info['is_apple_silicon'] = False

    return info