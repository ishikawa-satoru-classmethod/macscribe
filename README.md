# MacScribe

*Read this in other languages: [日本語](./README.ja.md) | [한국어](./README.ko.md) | [中文](./README.zh.md) | [Bahasa Indonesia](./README.id.md) | [हिन्दी](./README.hi.md).*

MLX Whisper based video transcription tool for Apple Silicon.

MacScribe transcribes audio and video files locally on your Mac using the
[MLX](https://github.com/ml-explore/mlx) port of OpenAI's Whisper model. It
ships a batch CLI, a realtime microphone CLI, and a Streamlit web UI.

## Features

- Fast on-device transcription powered by `mlx-whisper` (optimized for Apple
  Silicon).
- Three interfaces backed by the same core:
  - `macscribe` — batch CLI for files (video and audio).
  - `macscribe-realtime` — realtime CLI that transcribes microphone input.
  - `macscribe-web` — Streamlit web UI.
- Multiple output formats: `txt`, `srt`, `vtt`, `json`.
- Voice Activity Detection (VAD) for streaming via `onnxruntime`.
- Automatic language detection, with manual override (e.g. `en`, `ja`).
- Selectable Whisper model sizes.

## Requirements

- macOS on Apple Silicon (M1 / M2 / M3 / M4).
- Python >= 3.11.
- [`uv`](https://github.com/astral-sh/uv) for dependency management.
- `ffmpeg` available on `PATH` (used to decode media files).

Install `ffmpeg` via Homebrew if you don't have it yet:

```bash
brew install ffmpeg
```

## Installation

```bash
uv sync
```

This creates a `.venv` and installs all runtime dependencies declared in
`pyproject.toml`.

For development tools (`pytest`, `ruff`, `mypy`):

```bash
uv sync --extra dev
```

## Usage

Three launcher scripts live at the repository root and simply forward to the
right entrypoint via `uv run`.

### Batch CLI

```bash
# Basic usage
./macscribe input.mp4

# Specify model and language
./macscribe input.mp4 --model medium --language ja

# Multiple output formats
./macscribe input.mp4 --format txt --format srt --format vtt

# Process multiple files
./macscribe video1.mp4 video2.mp4 audio.mp3

# Specify output directory (default: ./output)
./macscribe input.mp4 --output ./subtitles

# Inspect available options
./macscribe --help
./macscribe --list-models
./macscribe --list-languages
```

### Realtime CLI

Transcribe live microphone input:

```bash
./macscribe-realtime
```

### Web UI

Launch the Streamlit application:

```bash
./macscribe-web
```

## Project Structure

```
macscribe/
├── macscribe              # batch CLI launcher
├── macscribe-realtime     # realtime CLI launcher
├── macscribe-web          # Streamlit launcher
├── pyproject.toml
├── src/
│   └── macscribe/
│       ├── __main__.py
│       ├── cli.py             # batch CLI entrypoint
│       ├── realtime_cli.py    # realtime CLI entrypoint
│       ├── app.py             # Streamlit app
│       ├── config.py
│       ├── utils.py
│       ├── core/              # transcriber, audio, VAD, streaming, models
│       └── formatters/        # txt / srt / vtt / json
└── tests/
```

## Benchmarks

Performance numbers across model sizes are documented in:

- [`BENCHMARK.md`](./BENCHMARK.md) (English)
- [`BENCHMARK.ja.md`](./BENCHMARK.ja.md) (Japanese)

## Development

```bash
# Install dev dependencies
uv sync --extra dev

# Run tests
uv run pytest

# Lint
uv run ruff check .

# Type-check
uv run mypy src
```

## License

This project is licensed under the [Apache License 2.0](./LICENSE).

See the [`NOTICE`](./NOTICE) file for additional attribution information
and the "Third-Party Notices" section below for the list of dependencies.

## Third-Party Notices

MacScribe depends on third-party software that is **not** redistributed in
this repository:

- **Python packages** declared in [`pyproject.toml`](./pyproject.toml). All
  runtime dependencies are distributed under permissive open-source
  licenses (MIT, BSD, Apache-2.0, MPL-2.0, etc.). Each package's license
  text is included in its own distribution; consult the upstream project
  for the full terms.
- **Machine-learning models** downloaded at runtime from Hugging Face:
  - [`mlx-community/whisper-*-mlx-8bit`](https://huggingface.co/mlx-community)
    — MLX / 8-bit conversions of OpenAI's Whisper. The original Whisper
    model is released under the
    [MIT License](https://github.com/openai/whisper/blob/main/LICENSE).
    Refer to each model card for any additional notices.
  - [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)
    — Silero VAD ONNX export, distributed under the MIT License.
- **`ffmpeg`** is invoked as an external command via `ffmpeg-python`
  (Apache-2.0). MacScribe does not bundle, link to, or modify FFmpeg;
  users must install it separately. FFmpeg itself is distributed under
  the LGPL or GPL depending on the build, and its license terms apply
  to your local installation independently of this project.
