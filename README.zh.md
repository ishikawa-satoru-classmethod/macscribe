# MacScribe

*用其他语言阅读: [English](./README.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [Bahasa Indonesia](./README.id.md) | [हिन्दी](./README.hi.md).*

适用于 Apple Silicon 的基于 MLX Whisper 的视频转录工具。

MacScribe 使用 OpenAI Whisper 的 [MLX](https://github.com/ml-explore/mlx)
移植版，在 Mac 上本地完成音频与视频文件的转录。同时提供批处理 CLI、实时麦克风
CLI 以及基于 Streamlit 的 Web UI 三种界面。

## 功能特性

- 基于 `mlx-whisper` 的高速本地转录（针对 Apple Silicon 优化）。
- 三种共享同一核心的界面：
  - `macscribe` — 用于文件（视频与音频）的批处理 CLI。
  - `macscribe-realtime` — 实时转录麦克风输入的 CLI。
  - `macscribe-web` — Streamlit Web UI。
- 支持多种输出格式：`txt` / `srt` / `vtt` / `json`。
- 通过 `onnxruntime` 提供 VAD（语音活动检测），支持流式处理。
- 自动语言检测，亦可手动指定（例如 `--language en`、`--language ja`）。
- 可选择 Whisper 模型尺寸。

## 系统要求

- 搭载 Apple Silicon 的 macOS（M1 / M2 / M3 / M4）。
- Python 3.11 及以上版本。
- [`uv`](https://github.com/astral-sh/uv)（用于依赖管理和启动脚本）。
- `ffmpeg` 已加入 `PATH`（用于解码媒体文件）。

如果尚未安装 `ffmpeg`，可通过 Homebrew 安装：

```bash
brew install ffmpeg
```

## 安装

```bash
uv sync
```

该命令会创建 `.venv`，并安装 `pyproject.toml` 中声明的全部运行时依赖。

如需开发工具（`pytest`、`ruff`、`mypy`）：

```bash
uv sync --extra dev
```

## 使用方法

仓库根目录下的三个启动脚本仅通过 `uv run` 转发到对应的入口点。

### 批处理 CLI

```bash
# 基本用法
./macscribe input.mp4

# 指定模型和语言
./macscribe input.mp4 --model medium --language ja

# 同时输出多种格式
./macscribe input.mp4 --format txt --format srt --format vtt

# 一次处理多个文件
./macscribe video1.mp4 video2.mp4 audio.mp3

# 指定输出目录（默认值：./output）
./macscribe input.mp4 --output ./subtitles

# 查看选项
./macscribe --help
./macscribe --list-models
./macscribe --list-languages
```

### 实时 CLI

实时转录麦克风输入：

```bash
./macscribe-realtime
```

### Web UI

启动 Streamlit 应用：

```bash
./macscribe-web
```

## 项目结构

```
macscribe/
├── macscribe              # 批处理 CLI 启动脚本
├── macscribe-realtime     # 实时 CLI 启动脚本
├── macscribe-web          # Streamlit 启动脚本
├── pyproject.toml
├── src/
│   └── macscribe/
│       ├── __main__.py
│       ├── cli.py             # 批处理 CLI 入口
│       ├── realtime_cli.py    # 实时 CLI 入口
│       ├── app.py             # Streamlit 应用
│       ├── config.py
│       ├── utils.py
│       ├── core/              # transcriber / audio / VAD / streaming / models
│       └── formatters/        # txt / srt / vtt / json
└── tests/
```

## 基准测试

不同模型尺寸的性能对比记录在以下文档中：

- [`BENCHMARK.md`](./BENCHMARK.md)（英文）
- [`BENCHMARK.ja.md`](./BENCHMARK.ja.md)（日文）

## 开发

```bash
# 安装开发依赖
uv sync --extra dev

# 运行测试
uv run pytest

# Lint
uv run ruff check .

# 类型检查
uv run mypy src
```

## 许可证

本项目采用 [Apache License 2.0](./LICENSE) 进行授权。

补充的署名信息请参见 [`NOTICE`](./NOTICE) 文件，依赖项的详细情况请参阅下方的
"第三方声明"小节。

## 第三方声明 (Third-Party Notices)

MacScribe 依赖以下第三方软件，但本仓库**不再分发**这些组件：

- [`pyproject.toml`](./pyproject.toml) 中声明的 **Python 软件包**。所有运行时
  依赖均以宽松型开源许可证（MIT、BSD、Apache-2.0、MPL-2.0 等）分发。每个包
  的许可证全文随其自身的发行版一同提供，完整条款请查阅相应的上游项目。
- 运行时从 Hugging Face 下载的 **机器学习模型**：
  - [`mlx-community/whisper-*-mlx-8bit`](https://huggingface.co/mlx-community)
    —— OpenAI Whisper 的 MLX / 8 位量化转换版本。原始 Whisper 模型以
    [MIT License](https://github.com/openai/whisper/blob/main/LICENSE)
    发布。请同时查看各模型卡，以确认是否有其他声明。
  - [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)
    —— Silero VAD 的 ONNX 导出版本，采用 MIT License 分发。
- **`ffmpeg`** 仅通过 `ffmpeg-python`（Apache-2.0）作为外部命令调用，
  MacScribe 既不捆绑、不静态链接，也不修改 FFmpeg。用户需自行安装。FFmpeg
  本身根据其构建方式以 LGPL 或 GPL 分发，其许可证条款独立于本项目，仅适用
  于用户本地安装的 FFmpeg。
