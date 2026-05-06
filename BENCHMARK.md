# MacScribe Benchmark Results

Per-model transcription performance measurements for `mlx_whisper.transcribe()`.

## Test Setup

| Item | Value |
|------|-------|
| Input file | `画面収録 2026-04-27 15.20.48.mov` (433 MB) |
| Video duration | **38 min 54 sec (2,334 sec)** |
| Extracted audio | 16 kHz mono WAV (71 MB) |
| Language hint | `language='ja'` (Japanese) |
| Hardware | **Apple M4 / 32 GB unified memory** |
| OS | macOS 26.4.1 |
| `mlx-whisper` version | 0.4.3 |
| Measurement scope | `mlx_whisper.transcribe()` invocation only — model load is **included**, model download and audio extraction are **excluded** |

## Results

| Model  | HuggingFace Repository                       | Elapsed Time        | Per Hour of Video | Realtime Factor | Output Chars |
|--------|---------------------------------------------|--------------------:|------------------:|----------------:|-------------:|
| tiny   | `mlx-community/whisper-tiny-mlx-8bit`       |  **59.80 s** (1.00 min) |  1.54 min |  **39.04x** |  11,327 |
| base   | `mlx-community/whisper-base-mlx-8bit`       |  **54.64 s** (0.91 min) |  1.40 min |  **42.73x** |  10,961 |
| small  | `mlx-community/whisper-small-mlx-8bit`      |  **75.28 s** (1.25 min) |  1.93 min |  **31.01x** |  10,539 |
| medium | `mlx-community/whisper-medium-mlx-8bit`     | **215.73 s** (3.60 min) |  5.55 min |  **10.82x** |  11,153 |
| large  | `mlx-community/whisper-large-v3-mlx-8bit`   | **678.58 s** (11.31 min) | 17.44 min |   **3.44x** |  11,397 |

## Observations

### 1. `base` is faster than `tiny` (54.6 s vs 59.8 s)

This is a known characteristic of MLX Whisper. While `base` (74M params) is larger
than `tiny` (39M params), the wider decoder reduces hallucinations and repetition
loops, which **shortens the total decoding step count** in practice. The character
count supports this: `tiny` produced 11,327 characters versus `base`'s 10,961,
indicating `tiny` likely emitted some duplicated segments.

### 2. `large` runs at 3.44x realtime even with the full v3 model

Using `whisper-large-v3-mlx-8bit` (full 1550M parameters, 8-bit quantized),
the 38-minute 54-second clip was transcribed in 11.31 minutes. On Apple M4 + MLX,
the full multilingual `large-v3` is comfortably faster than realtime — practical
for most workflows.

### 3. README processing-time estimates are conservative on M4

The `README.md` claims roughly "30–60 min for a 1-hour video at large." This M4
measurement shows **17.4 min per hour of video** for large — about half the
upper-bound estimate. The README estimates appear to target M1/M2-class hardware;
M4 is roughly 2x faster.

### 4. Output character-count trend

| Model  | Chars   | Notes |
|--------|--------:|-------|
| tiny   | 11,327 | Slightly inflated (likely repetitions) |
| base   | 10,961 | Balanced |
| small  | 10,539 | Concise |
| medium | 11,153 | Standard |
| large  | **11,397** | **Most detailed** — full v3 captures fillers and ambiguous speech |

The full `large-v3` produces the highest character count, consistent with its
ability to transcribe fillers, hesitations, and low-confidence segments that
smaller models tend to drop.

## Relative Performance on M4

Normalizing to the fastest model in this run:

```
base   : 1.00x  (baseline — fastest)
tiny   : 1.10x  (slightly slower than base)
small  : 1.38x
medium : 3.95x
large  : 12.42x
```

## Recommended Model Selection

| Priority | Recommended Model | Rationale |
|----------|-------------------|-----------|
| Maximum accuracy (multilingual, including Thai/Cantonese) | **large** | Full `large-v3`, 11.3 min for 38 min audio |
| Balanced accuracy / speed | **medium** | 3.6 min for 38 min audio, strong accuracy |
| Real-time / batch throughput on long content | **base** | 55 sec for 38 min audio, surprisingly accurate for its size |
| Quick draft / smoke test | **tiny** | 60 sec for 38 min audio, lowest accuracy |

For Japanese-language workloads on Apple M4, **`base` offers the best speed/accuracy tradeoff**, and `large` is fully usable in interactive workflows.

## Reproduction

To reproduce these numbers on your own machine:

```bash
# 1. Extract audio once (untimed)
ffmpeg -y -i INPUT.mov -ar 16000 -ac 1 -acodec pcm_s16le audio.wav

# 2. Pre-download all five models (untimed)
uv run python -c "
from huggingface_hub import snapshot_download
from macscribe.core.models import MODELS
for name, info in MODELS.items():
    snapshot_download(repo_id=info.hf_repo)
"ｓ

# 3. Time each model
uv run python -c "
import time, mlx_whisper
from macscribe.core.models import MODELS
for name, info in MODELS.items():
    t0 = time.perf_counter()
    mlx_whisper.transcribe('audio.wav', path_or_hf_repo=info.hf_repo, language='ja', verbose=False)
    print(f'{name}: {time.perf_counter()-t0:.2f}s')
"
```

Numbers will vary by hardware (M1 / M2 / M3 / M4 generations differ significantly),
audio content (silence vs dense speech), and language.
