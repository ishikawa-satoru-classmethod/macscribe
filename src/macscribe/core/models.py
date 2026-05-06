"""Model management for MLX Whisper."""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import mlx_whisper
import numpy as np
from huggingface_hub import HfApi, scan_cache_dir, snapshot_download
from rich.console import Console

# MLX uses Apple's Metal command queues, which crash when two threads commit
# overlapping work (the [_MTLCommandBuffer commit]:691 family of errors).
# Serializing every transcribe call across the process is the simplest way
# to avoid that — Whisper inference is the expensive step anyway, so the
# extra waiting matches what users expect.
_MLX_TRANSCRIBE_LOCK = threading.Lock()

console = Console()


@dataclass
class ModelInfo:
    """Information about a Whisper model."""

    name: str
    hf_repo: str  # Hugging Face repository ID
    size_mb: int
    description: str
    relative_speed: str
    accuracy: str


# Available Whisper models.
# IMPORTANT: mlx_whisper 0.4.x's load_model only recognizes weights.npz / weights.safetensors.
# Repos that ship only model.safetensors (e.g. whisper-large-v3-mlx-4bit, whisper-large-v3-turbo-8bit)
# fail to load with "[load_npz] Input must be a zip file". We use mlx-community 8bit-quantized
# repos that include weights.npz across all sizes for accuracy-first behavior. For large, this
# means the full large-v3 (1550M params, 8bit) rather than the pruned turbo variant.
MODELS: Dict[str, ModelInfo] = {
    "tiny": ModelInfo(
        name="tiny",
        hf_repo="mlx-community/whisper-tiny-mlx-8bit",
        size_mb=56,
        description="Fastest model, 8bit quantized",
        relative_speed="Fastest",
        accuracy="Low",
    ),
    "base": ModelInfo(
        name="base",
        hf_repo="mlx-community/whisper-base-mlx-8bit",
        size_mb=98,
        description="Fast model, 8bit quantized",
        relative_speed="Fast",
        accuracy="Basic",
    ),
    "small": ModelInfo(
        name="small",
        hf_repo="mlx-community/whisper-small-mlx-8bit",
        size_mb=282,
        description="Balanced speed and accuracy, 8bit quantized",
        relative_speed="Balanced",
        accuracy="Good",
    ),
    "medium": ModelInfo(
        name="medium",
        hf_repo="mlx-community/whisper-medium-mlx-8bit",
        size_mb=825,
        description="High accuracy (default), 8bit quantized",
        relative_speed="Slow",
        accuracy="High",
    ),
    "large": ModelInfo(
        name="large",
        hf_repo="mlx-community/whisper-large-v3-mlx-8bit",
        size_mb=1628,
        description="Full large-v3 multilingual accuracy, 8bit quantized",
        relative_speed="Slowest",
        accuracy="Highest",
    ),
}

# Default model to use
DEFAULT_MODEL = "medium"


class ModelManager:
    """Manages MLX Whisper model loading and caching."""

    def __init__(self, cache_dir: Optional[Path] = None, auto_update: bool = True) -> None:
        """Initialize ModelManager.

        Args:
            cache_dir: Directory to cache models. Uses default if None.
            auto_update: Whether to automatically check and download model updates.
        """
        self.cache_dir = cache_dir
        self.auto_update = auto_update
        self._hf_api = HfApi()
        self._update_checked: set = set()
        self._local_commit_cache: Dict[str, Optional[str]] = {}

    def get_available_models(self) -> Dict[str, ModelInfo]:
        """Get information about all available models.

        Returns:
            Dictionary of model name to ModelInfo.
        """
        return MODELS.copy()

    def is_valid_model(self, model_name: str) -> bool:
        """Check if a model name is valid.

        Args:
            model_name: Name of the model to check.

        Returns:
            True if the model name is valid.
        """
        return model_name in MODELS

    def get_model_info(self, model_name: str) -> Optional[ModelInfo]:
        """Get information about a specific model.

        Args:
            model_name: Name of the model.

        Returns:
            ModelInfo for the model, or None if not found.
        """
        return MODELS.get(model_name)

    def _get_local_model_commit(self, hf_repo: str) -> Optional[str]:
        """Get local model commit hash from cache.

        Args:
            hf_repo: Hugging Face repository ID.

        Returns:
            Commit hash if model is cached locally, None otherwise.
        """
        if hf_repo in self._local_commit_cache:
            return self._local_commit_cache[hf_repo]

        result: Optional[str] = None
        try:
            cache_info = scan_cache_dir()
            for repo in cache_info.repos:
                if repo.repo_id == hf_repo:
                    for revision in repo.revisions:
                        result = revision.commit_hash
                        break
                    break
        except Exception:
            result = None

        self._local_commit_cache[hf_repo] = result
        return result

    def _get_remote_model_commit(self, hf_repo: str) -> Optional[str]:
        """Get remote model commit hash from Hugging Face.

        Args:
            hf_repo: Hugging Face repository ID.

        Returns:
            Latest commit hash from remote, None if request fails.
        """
        try:
            model_info = self._hf_api.model_info(hf_repo)
            return model_info.sha
        except Exception:
            return None

    def check_for_update(self, model_name: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """Check if a model update is available.

        Args:
            model_name: Name of the model to check.

        Returns:
            Tuple of (needs_update, local_hash, remote_hash).
            needs_update is True if an update is available.
        """
        model_info = MODELS.get(model_name)
        if model_info is None:
            return (False, None, None)

        hf_repo = model_info.hf_repo

        local_hash = self._get_local_model_commit(hf_repo)
        if local_hash is None:
            # Model not downloaded yet, will be downloaded on first use
            return (False, None, None)

        remote_hash = self._get_remote_model_commit(hf_repo)
        if remote_hash is None:
            # Network error, skip update check
            return (False, local_hash, None)

        needs_update = local_hash != remote_hash
        return (needs_update, local_hash, remote_hash)

    def download_update(self, model_name: str) -> bool:
        """Download the latest version of a model.

        Args:
            model_name: Name of the model to update.

        Returns:
            True if download was successful, False otherwise.
        """
        model_info = MODELS.get(model_name)
        if model_info is None:
            return False

        console.print(f"[cyan]Downloading latest version of {model_name} model...[/cyan]")
        try:
            snapshot_download(repo_id=model_info.hf_repo)
        except Exception as e:
            console.print(f"[red]✗ Failed to download {model_name}: {e}[/red]")
            return False

        # Invalidate cached local commit so the next check_for_update sees the new revision
        self._local_commit_cache.pop(model_info.hf_repo, None)
        console.print(f"[green]✓ Model {model_name} updated successfully[/green]")
        return True

    def _check_and_update_model(self, model_name: str) -> bool:
        """Check for updates and download if available (for CLI use).

        At most one network check per (instance, model) — prevents the per-call HTTP
        request when batch-transcribing multiple files with the same ModelManager.

        Args:
            model_name: Name of the model to check and update.

        Returns:
            True if model was updated, False otherwise.
        """
        if model_name in self._update_checked:
            return False
        self._update_checked.add(model_name)

        needs_update, _, _ = self.check_for_update(model_name)
        if needs_update:
            console.print(f"[yellow]Model update available for {model_name}[/yellow]")
            return self.download_update(model_name)

        return False

    def transcribe_array(
        self,
        audio: np.ndarray,
        model_name: str = DEFAULT_MODEL,
        language: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """Transcribe a 16 kHz mono float32 numpy array directly.

        This bypasses the file path entry point and is intended for streaming
        transcription where the audio buffer is already in memory.

        Args:
            audio: 1-D numpy array of float32 PCM samples at 16 kHz.
            model_name: Whisper model identifier (see :data:`MODELS`).
            language: Whisper language code, or None to auto-detect.
            **kwargs: Forwarded to ``mlx_whisper.transcribe``.

        Returns:
            Transcription result dictionary (same shape as
            :meth:`transcribe`).

        Raises:
            ValueError: If model name is invalid or audio is not 1-D float32.
            RuntimeError: If MLX Whisper raises during decoding.
        """
        if audio.ndim != 1:
            raise ValueError(f"transcribe_array requires 1-D mono audio, got shape {audio.shape}")
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        return self._transcribe_impl(audio, model_name, language, **kwargs)

    def transcribe(
        self,
        audio_path: str,
        model_name: str = DEFAULT_MODEL,
        language: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """Transcribe audio using specified model.

        Args:
            audio_path: Path to audio file to transcribe.
            model_name: Name of model to use.
            language: Language code (e.g., 'en', 'ja'). Auto-detect if None.
            **kwargs: Additional arguments passed to transcribe.

        Returns:
            Transcription result dictionary.

        Raises:
            ValueError: If model name is invalid.
            RuntimeError: If transcription fails.
        """
        return self._transcribe_impl(audio_path, model_name, language, **kwargs)

    def _transcribe_impl(
        self, audio: Union[str, np.ndarray], model_name: str, language: Optional[str], **kwargs
    ) -> dict:
        """Shared implementation for file-path and numpy array entry points."""
        model_info = MODELS.get(model_name)
        if model_info is None:
            raise ValueError(f"Invalid model name: {model_name}")

        # Check for model updates if auto_update is enabled
        if self.auto_update:
            self._check_and_update_model(model_name)

        try:
            console.print("[cyan]Starting transcription...[/cyan]")

            if model_name == "large":
                console.print(
                    "[yellow]⚠️  Using large (whisper-large-v3, 8bit). "
                    "First-time download may take several minutes.[/yellow]"
                )

            # Prepare transcription options
            options = {"path_or_hf_repo": model_info.hf_repo, "verbose": False}

            # Add language if specified
            if language:
                options["language"] = language
                console.print(f"[cyan]Language: {language}[/cyan]")
            else:
                console.print("[cyan]Language: Auto-detect[/cyan]")

            # Add any additional options
            options.update(kwargs)

            # Perform transcription. Serialize across threads so concurrent
            # callers don't crash MLX's Metal queues.
            with _MLX_TRANSCRIBE_LOCK:
                result = mlx_whisper.transcribe(audio, **options)

            console.print("[green]✓ Transcription complete[/green]")
            return result

        except Exception as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg:
                raise RuntimeError(
                    f"Out of memory error. Try using a smaller model (e.g., 'small' or 'base'). "
                    f"Original error: {e}"
                ) from e
            if "not found" in error_msg or "does not exist" in error_msg:
                raise RuntimeError(
                    f"Model download failed. Please check your internet connection. "
                    f"Original error: {e}"
                ) from e
            raise RuntimeError(f"Transcription failed: {e}") from e
