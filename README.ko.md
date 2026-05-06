# MacScribe

*다른 언어로 읽기: [English](./README.md) | [日本語](./README.ja.md) | [中文](./README.zh.md) | [Bahasa Indonesia](./README.id.md) | [हिन्दी](./README.hi.md).*

Apple Silicon용 MLX Whisper 기반 영상 전사 도구.

MacScribe는 OpenAI Whisper의 [MLX](https://github.com/ml-explore/mlx) 포트를
사용해 Mac에서 로컬로 오디오·비디오 파일을 전사합니다. 배치 CLI, 실시간 마이크
CLI, 그리고 Streamlit 웹 UI 세 가지 인터페이스를 함께 제공합니다.

## 주요 기능

- `mlx-whisper` 기반의 빠른 온디바이스 전사 (Apple Silicon에 최적화).
- 동일한 코어를 공유하는 세 가지 인터페이스:
  - `macscribe` — 파일(비디오·오디오) 전용 배치 CLI.
  - `macscribe-realtime` — 마이크 입력을 실시간으로 전사하는 CLI.
  - `macscribe-web` — Streamlit 웹 UI.
- 다양한 출력 형식 지원: `txt` / `srt` / `vtt` / `json`.
- `onnxruntime` 기반 VAD(음성 구간 감지)로 스트리밍 지원.
- 자동 언어 감지. `--language en` / `--language ja`처럼 수동 지정도 가능.
- Whisper 모델 크기를 선택 가능.

## 요구 사항

- Apple Silicon 기반 macOS (M1 / M2 / M3 / M4).
- Python 3.11 이상.
- [`uv`](https://github.com/astral-sh/uv) (의존성 관리 및 런처 스크립트에 사용).
- `ffmpeg`이 `PATH`에 등록되어 있어야 함 (미디어 파일 디코딩에 사용).

`ffmpeg`이 설치되어 있지 않다면 Homebrew로 설치하세요:

```bash
brew install ffmpeg
```

## 설치

```bash
uv sync
```

`pyproject.toml`에 정의된 모든 런타임 의존성이 설치되며 `.venv`가 생성됩니다.

개발용 도구(`pytest`, `ruff`, `mypy`)까지 설치하려면:

```bash
uv sync --extra dev
```

## 사용법

저장소 루트에 있는 세 개의 런처 스크립트는 단순히 `uv run`을 통해 해당
엔트리포인트를 호출하는 래퍼입니다.

### 배치 CLI

```bash
# 기본 사용
./macscribe input.mp4

# 모델과 언어 지정
./macscribe input.mp4 --model medium --language ja

# 여러 형식으로 동시에 출력
./macscribe input.mp4 --format txt --format srt --format vtt

# 여러 파일을 한 번에 처리
./macscribe video1.mp4 video2.mp4 audio.mp3

# 출력 디렉터리 지정 (기본값: ./output)
./macscribe input.mp4 --output ./subtitles

# 옵션 확인
./macscribe --help
./macscribe --list-models
./macscribe --list-languages
```

### 실시간 CLI

마이크 입력을 실시간으로 전사합니다:

```bash
./macscribe-realtime
```

### 웹 UI

Streamlit 애플리케이션을 실행합니다:

```bash
./macscribe-web
```

## 프로젝트 구조

```
macscribe/
├── macscribe              # 배치 CLI 런처
├── macscribe-realtime     # 실시간 CLI 런처
├── macscribe-web          # Streamlit 런처
├── pyproject.toml
├── src/
│   └── macscribe/
│       ├── __main__.py
│       ├── cli.py             # 배치 CLI 엔트리포인트
│       ├── realtime_cli.py    # 실시간 CLI 엔트리포인트
│       ├── app.py             # Streamlit 앱
│       ├── config.py
│       ├── utils.py
│       ├── core/              # transcriber / audio / VAD / streaming / models
│       └── formatters/        # txt / srt / vtt / json
└── tests/
```

## 벤치마크

모델 크기별 성능 비교는 다음 문서에 정리되어 있습니다:

- [`BENCHMARK.md`](./BENCHMARK.md) (영어)
- [`BENCHMARK.ja.md`](./BENCHMARK.ja.md) (일본어)

## 개발

```bash
# 개발용 의존성 설치
uv sync --extra dev

# 테스트
uv run pytest

# 린트
uv run ruff check .

# 타입 체크
uv run mypy src
```

## 라이선스

본 프로젝트는 [Apache License 2.0](./LICENSE) 하에 배포됩니다.

추가 귀속(attribution) 정보는 [`NOTICE`](./NOTICE) 파일을, 의존성 관련 세부
사항은 아래의 "타사 고지(Third-Party Notices)" 섹션을 참고하세요.

## 타사 고지 (Third-Party Notices)

MacScribe는 다음과 같은 타사 소프트웨어에 의존하지만, 본 저장소에서 **재배포
하지 않습니다**.

- [`pyproject.toml`](./pyproject.toml)에 선언된 **Python 패키지**. 모든
  런타임 의존성은 허용적(permissive) 오픈 소스 라이선스(MIT, BSD,
  Apache-2.0, MPL-2.0 등)로 배포됩니다. 각 패키지의 라이선스 전문은 해당
  배포물에 포함되어 있으니, 전체 조건은 각 업스트림 프로젝트를 참조하세요.
- 런타임에 Hugging Face에서 다운로드되는 **머신러닝 모델**:
  - [`mlx-community/whisper-*-mlx-8bit`](https://huggingface.co/mlx-community)
    — OpenAI Whisper의 MLX / 8비트 양자화 변환본. 원본 Whisper 모델은
    [MIT License](https://github.com/openai/whisper/blob/main/LICENSE)
    하에 공개되어 있습니다. 모델 카드에 추가 고지가 있는지 함께
    확인하세요.
  - [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)
    — Silero VAD의 ONNX 내보내기 버전, MIT License로 배포됩니다.
- **`ffmpeg`** 는 `ffmpeg-python`(Apache-2.0)을 통해 외부 명령어로 호출될
  뿐이며, MacScribe는 FFmpeg을 번들·정적 링크·수정하지 않습니다. 사용자는
  FFmpeg을 별도로 설치해야 합니다. FFmpeg 자체는 빌드 구성에 따라 LGPL
  또는 GPL로 배포되며, 해당 라이선스 조건은 사용자 환경의 FFmpeg 설치에
  대해 본 프로젝트와는 독립적으로 적용됩니다.
