# MacScribe

*他の言語で読む: [English](./README.md) | [한국어](./README.ko.md) | [中文](./README.zh.md) | [Bahasa Indonesia](./README.id.md) | [हिन्दी](./README.hi.md).*

Apple Silicon 向けの MLX Whisper ベース動画文字起こしツール。

MacScribe は、OpenAI Whisper の [MLX](https://github.com/ml-explore/mlx)
移植版を利用して、Mac 上でローカルに音声・動画ファイルの文字起こしを行います。
バッチ CLI、リアルタイムマイク CLI、Streamlit Web UI の 3 つのインターフェースを
同梱しています。

## 特長

- `mlx-whisper` による高速なオンデバイス文字起こし (Apple Silicon に最適化)。
- 同じコアを共有する 3 つのインターフェース:
  - `macscribe` — ファイル (動画・音声) 向けバッチ CLI。
  - `macscribe-realtime` — マイク入力をリアルタイムに文字起こしする CLI。
  - `macscribe-web` — Streamlit Web UI。
- 複数の出力フォーマットに対応: `txt` / `srt` / `vtt` / `json`。
- `onnxruntime` による VAD (音声区間検出) でストリーミングに対応。
- 自動言語判定。`--language en` / `--language ja` のような手動指定も可能。
- Whisper モデルサイズを選択可能。

## 動作要件

- Apple Silicon 搭載 macOS (M1 / M2 / M3 / M4)。
- Python 3.11 以上。
- [`uv`](https://github.com/astral-sh/uv) (依存解決とランチャースクリプトで使用)。
- `ffmpeg` が `PATH` に通っていること (メディアファイルのデコードに使用)。

`ffmpeg` が未インストールの場合は Homebrew で導入してください:

```bash
brew install ffmpeg
```

## インストール

```bash
uv sync
```

`pyproject.toml` に記載された実行時依存をすべてインストールし、`.venv` を作成します。

開発用ツール (`pytest`, `ruff`, `mypy`) も入れる場合:

```bash
uv sync --extra dev
```

## 使い方

リポジトリ直下にある 3 つのランチャースクリプトは、`uv run` を介して
それぞれのエントリポイントを呼び出すだけのシンプルなラッパーです。

### バッチ CLI

```bash
# 基本
./macscribe input.mp4

# モデルと言語を指定
./macscribe input.mp4 --model medium --language ja

# 複数フォーマットで出力
./macscribe input.mp4 --format txt --format srt --format vtt

# 複数ファイルを一括処理
./macscribe video1.mp4 video2.mp4 audio.mp3

# 出力先ディレクトリを指定 (デフォルト: ./output)
./macscribe input.mp4 --output ./subtitles

# オプション一覧
./macscribe --help
./macscribe --list-models
./macscribe --list-languages
```

### リアルタイム CLI

マイク入力をリアルタイムに文字起こしします:

```bash
./macscribe-realtime
```

### Web UI

Streamlit アプリを起動します:

```bash
./macscribe-web
```

## プロジェクト構成

```
macscribe/
├── macscribe              # バッチ CLI ランチャー
├── macscribe-realtime     # リアルタイム CLI ランチャー
├── macscribe-web          # Streamlit ランチャー
├── pyproject.toml
├── src/
│   └── macscribe/
│       ├── __main__.py
│       ├── cli.py             # バッチ CLI のエントリポイント
│       ├── realtime_cli.py    # リアルタイム CLI のエントリポイント
│       ├── app.py             # Streamlit アプリ
│       ├── config.py
│       ├── utils.py
│       ├── core/              # transcriber / audio / VAD / streaming / models
│       └── formatters/        # txt / srt / vtt / json
└── tests/
```

## ベンチマーク

モデルサイズごとの性能比較は以下にまとめています:

- [`BENCHMARK.md`](./BENCHMARK.md) (英語)
- [`BENCHMARK.ja.md`](./BENCHMARK.ja.md) (日本語)

## 開発

```bash
# 開発用依存をインストール
uv sync --extra dev

# テスト
uv run pytest

# Lint
uv run ruff check .

# 型チェック
uv run mypy src
```

## ライセンス

本プロジェクトは [Apache License 2.0](./LICENSE) のもとで公開されています。

帰属表示の補足は [`NOTICE`](./NOTICE) ファイル、依存関係の詳細は下記の
「サードパーティ通知」を参照してください。

## サードパーティ通知

MacScribe は以下のサードパーティ製ソフトウェアに依存していますが、本リポジトリ
には **再配布していません**。

- [`pyproject.toml`](./pyproject.toml) で宣言している **Python パッケージ**。
  実行時依存はすべて Permissive 系のオープンソースライセンス
  (MIT、BSD、Apache-2.0、MPL-2.0 など) で配布されています。各パッケージの
  ライセンス文は配布物に同梱されているので、完全な条文は各上流プロジェクトを
  参照してください。
- 実行時に Hugging Face からダウンロードされる **機械学習モデル**:
  - [`mlx-community/whisper-*-mlx-8bit`](https://huggingface.co/mlx-community)
    — OpenAI Whisper の MLX / 8 ビット量子化変換。オリジナルの Whisper モデル
    は [MIT License](https://github.com/openai/whisper/blob/main/LICENSE)
    で公開されています。各モデルカードに追加の注意事項がある場合があります。
  - [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)
    — Silero VAD の ONNX エクスポート。MIT License で配布されています。
- **`ffmpeg`** は `ffmpeg-python` (Apache-2.0) を介して外部コマンドとして
  呼び出すのみで、MacScribe は同梱・静的リンク・改変のいずれも行っていません。
  ユーザーが別途インストールする必要があります。FFmpeg はビルド構成により
  LGPL または GPL で配布されており、それらのライセンス条件はユーザー環境の
  FFmpeg インストールに対して本プロジェクトとは独立に適用されます。
