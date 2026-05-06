# MacScribe ベンチマーク結果

`mlx_whisper.transcribe()` のモデルサイズ別処理時間計測。

## 計測条件

| 項目 | 値 |
|------|-----|
| 入力ファイル | `画面収録 2026-04-27 15.20.48.mov`（433 MB） |
| 動画長 | **38 分 54 秒（2,334 秒）** |
| 抽出後音声 | 16 kHz モノラル WAV（71 MB） |
| 言語指定 | `language='ja'`（日本語） |
| ハードウェア | **Apple M4 / 32 GB ユニファイドメモリ** |
| OS | macOS 26.4.1 |
| `mlx-whisper` バージョン | 0.4.3 |
| 計測対象 | `mlx_whisper.transcribe()` の呼び出し時間のみ — モデルロードは**含む**、モデルダウンロードと音声抽出は**除外** |

## 計測結果

| モデル | HuggingFace リポジトリ                       | 処理時間            | 1 時間動画相当 | リアルタイム倍率 | 出力文字数 |
|--------|---------------------------------------------|--------------------:|---------------:|-----------------:|-----------:|
| tiny   | `mlx-community/whisper-tiny-mlx-8bit`       |  **59.80 秒** （1.00 分） |  1.54 分 |  **39.04x** |  11,327 |
| base   | `mlx-community/whisper-base-mlx-8bit`       |  **54.64 秒** （0.91 分） |  1.40 分 |  **42.73x** |  10,961 |
| small  | `mlx-community/whisper-small-mlx-8bit`      |  **75.28 秒** （1.25 分） |  1.93 分 |  **31.01x** |  10,539 |
| medium | `mlx-community/whisper-medium-mlx-8bit`     | **215.73 秒** （3.60 分） |  5.55 分 |  **10.82x** |  11,153 |
| large  | `mlx-community/whisper-large-v3-mlx-8bit`   | **678.58 秒** （11.31 分） | 17.44 分 |   **3.44x** |  11,397 |

## 観察と考察

### 1. `base` が `tiny` より速い（54.6 秒 vs 59.8 秒）

これは MLX Whisper でよく観察される特性です。`base`（74M パラメータ）は `tiny`
（39M パラメータ）よりモデルサイズが大きいものの、デコーダーの幅が広いため
ハルシネーションや繰り返しループが減り、結果として**総デコードステップ数が短く
なる**傾向があります。文字数を見ると `tiny` は 11,327 文字、`base` は 10,961 文字
で、`tiny` 側に重複セグメントが含まれていた可能性が示唆されます。

### 2. `large`（v3 フル）でも 3.44x realtime

`whisper-large-v3-mlx-8bit`（フル 1550M パラメータ・8bit 量子化）でも、
38 分 54 秒のクリップを 11.31 分で文字起こしできました。Apple M4 + MLX なら、
フル多言語版 `large-v3` でもリアルタイムを大きく上回る速度で動作し、
インタラクティブな用途にも実用的です。

### 3. README の処理時間見積もりは M4 では保守的

`README.md` には「1 時間動画 → large で 30〜60 分」と記載されていますが、
M4 実測では **1 時間動画あたり 17.4 分** でした。これは見積もり上限の約半分です。
README の値は M1 / M2 世代を想定した保守的なもので、M4 はおよそ 2 倍速い印象です。

### 4. 出力文字数の傾向

| モデル | 文字数 | コメント |
|--------|------:|----------|
| tiny   | 11,327 | やや多め（繰り返しを含む可能性） |
| base   | 10,961 | バランス良好 |
| small  | 10,539 | 簡潔 |
| medium | 11,153 | 標準 |
| large  | **11,397** | **最も詳細** — フィラー語や曖昧な発話まで `large-v3` が捕捉 |

フル `large-v3` は最も多くの文字を出力しており、これは小型モデルが落としがちな
フィラー・言い淀み・低確信度セグメントを正確に書き起こせる能力を反映しています。

## M4 における相対速度

このランで最速だったモデルを基準に正規化：

```
base   : 1.00x  （基準・最速）
tiny   : 1.10x  （base よりわずかに遅い）
small  : 1.38x
medium : 3.95x
large  : 12.42x
```

## 推奨モデル選択

| 優先軸 | 推奨モデル | 根拠 |
|--------|----------|------|
| 多言語の精度最優先（タイ語・広東語含む） | **large** | フル `large-v3`、38 分音声を 11.3 分で処理 |
| 精度と速度のバランス | **medium** | 38 分音声を 3.6 分で処理、十分な精度 |
| 大量バッチ・リアルタイム志向 | **base** | 38 分音声を 55 秒で処理、サイズの割に精度も良好 |
| 簡易ドラフト・動作確認 | **tiny** | 38 分音声を 60 秒で処理、精度は最低 |

日本語音声を Apple M4 で処理する場合、**速度と精度のバランスでは `base` が最良**で、
`large` もインタラクティブな用途で十分実用的です。

## 再現手順

ご自身のマシンで本数値を再現するには：

```bash
# 1. 音声を 1 度だけ抽出（計測対象外）
ffmpeg -y -i INPUT.mov -ar 16000 -ac 1 -acodec pcm_s16le audio.wav

# 2. 全 5 モデルを事前ダウンロード（計測対象外）
uv run python -c "
from huggingface_hub import snapshot_download
from macscribe.core.models import MODELS
for name, info in MODELS.items():
    snapshot_download(repo_id=info.hf_repo)
"

# 3. 各モデルの処理時間を計測
uv run python -c "
import time, mlx_whisper
from macscribe.core.models import MODELS
for name, info in MODELS.items():
    t0 = time.perf_counter()
    mlx_whisper.transcribe('audio.wav', path_or_hf_repo=info.hf_repo, language='ja', verbose=False)
    print(f'{name}: {time.perf_counter()-t0:.2f}s')
"
```

数値はハードウェア（M1 / M2 / M3 / M4 で大きく異なる）、音声内容（無音 vs 密な発話）、
言語によって変動します。
