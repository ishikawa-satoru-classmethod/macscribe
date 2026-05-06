# MacScribe

*Baca dalam bahasa lain: [English](./README.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [中文](./README.zh.md) | [हिन्दी](./README.hi.md).*

Alat transkripsi video berbasis MLX Whisper untuk Apple Silicon.

MacScribe melakukan transkripsi berkas audio dan video secara lokal di Mac
Anda menggunakan port [MLX](https://github.com/ml-explore/mlx) dari model
Whisper milik OpenAI. Tersedia tiga antarmuka: CLI batch, CLI realtime untuk
mikrofon, dan UI web berbasis Streamlit.

## Fitur

- Transkripsi cepat di perangkat berkat `mlx-whisper` (dioptimalkan untuk
  Apple Silicon).
- Tiga antarmuka yang berbagi inti yang sama:
  - `macscribe` — CLI batch untuk berkas (video maupun audio).
  - `macscribe-realtime` — CLI realtime yang mentranskripsi input mikrofon.
  - `macscribe-web` — UI web berbasis Streamlit.
- Beberapa format keluaran: `txt`, `srt`, `vtt`, `json`.
- Voice Activity Detection (VAD) untuk streaming melalui `onnxruntime`.
- Deteksi bahasa otomatis, dengan opsi penetapan manual (mis. `--language en`,
  `--language ja`).
- Ukuran model Whisper dapat dipilih.

## Persyaratan

- macOS pada Apple Silicon (M1 / M2 / M3 / M4).
- Python versi 3.11 atau lebih baru.
- [`uv`](https://github.com/astral-sh/uv) untuk pengelolaan dependensi.
- `ffmpeg` tersedia pada `PATH` (digunakan untuk mendekode berkas media).

Pasang `ffmpeg` melalui Homebrew jika belum tersedia:

```bash
brew install ffmpeg
```

## Instalasi

```bash
uv sync
```

Perintah ini akan membuat `.venv` dan memasang seluruh dependensi runtime yang
dideklarasikan pada `pyproject.toml`.

Untuk peralatan pengembangan (`pytest`, `ruff`, `mypy`):

```bash
uv sync --extra dev
```

## Penggunaan

Tiga skrip peluncur pada direktori akar repositori meneruskan eksekusi ke
entrypoint yang sesuai melalui `uv run`.

### CLI Batch

```bash
# Penggunaan dasar
./macscribe input.mp4

# Tentukan model dan bahasa
./macscribe input.mp4 --model medium --language ja

# Beberapa format keluaran sekaligus
./macscribe input.mp4 --format txt --format srt --format vtt

# Memproses beberapa berkas sekaligus
./macscribe video1.mp4 video2.mp4 audio.mp3

# Tentukan direktori keluaran (bawaan: ./output)
./macscribe input.mp4 --output ./subtitles

# Lihat opsi yang tersedia
./macscribe --help
./macscribe --list-models
./macscribe --list-languages
```

### CLI Realtime

Transkripsi input mikrofon secara realtime:

```bash
./macscribe-realtime
```

### UI Web

Jalankan aplikasi Streamlit:

```bash
./macscribe-web
```

## Struktur Proyek

```
macscribe/
├── macscribe              # Peluncur CLI batch
├── macscribe-realtime     # Peluncur CLI realtime
├── macscribe-web          # Peluncur Streamlit
├── pyproject.toml
├── src/
│   └── macscribe/
│       ├── __main__.py
│       ├── cli.py             # Entrypoint CLI batch
│       ├── realtime_cli.py    # Entrypoint CLI realtime
│       ├── app.py             # Aplikasi Streamlit
│       ├── config.py
│       ├── utils.py
│       ├── core/              # transcriber / audio / VAD / streaming / models
│       └── formatters/        # txt / srt / vtt / json
└── tests/
```

## Tolok Ukur (Benchmark)

Perbandingan kinerja antar ukuran model didokumentasikan pada:

- [`BENCHMARK.md`](./BENCHMARK.md) (bahasa Inggris)
- [`BENCHMARK.ja.md`](./BENCHMARK.ja.md) (bahasa Jepang)

## Pengembangan

```bash
# Pasang dependensi pengembangan
uv sync --extra dev

# Jalankan pengujian
uv run pytest

# Lint
uv run ruff check .

# Pemeriksaan tipe
uv run mypy src
```

## Lisensi

Proyek ini dilisensikan di bawah [Apache License 2.0](./LICENSE).

Informasi atribusi tambahan tersedia pada berkas [`NOTICE`](./NOTICE), dan
rincian dependensi tercantum pada bagian "Third-Party Notices" di bawah ini.

## Third-Party Notices

MacScribe bergantung pada perangkat lunak pihak ketiga yang **tidak**
didistribusikan ulang di dalam repositori ini:

- **Paket Python** yang dideklarasikan pada
  [`pyproject.toml`](./pyproject.toml). Seluruh dependensi runtime
  didistribusikan di bawah lisensi sumber terbuka yang permisif
  (MIT, BSD, Apache-2.0, MPL-2.0, dan sebagainya). Teks lisensi setiap
  paket disertakan pada distribusinya masing-masing; lihat proyek hulu
  untuk syarat yang lengkap.
- **Model machine learning** yang diunduh saat runtime dari Hugging Face:
  - [`mlx-community/whisper-*-mlx-8bit`](https://huggingface.co/mlx-community)
    — konversi MLX / 8-bit dari Whisper milik OpenAI. Model Whisper asli
    dirilis di bawah
    [MIT License](https://github.com/openai/whisper/blob/main/LICENSE).
    Periksa kartu model masing-masing untuk pemberitahuan tambahan.
  - [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)
    — ekspor ONNX dari Silero VAD, didistribusikan di bawah MIT License.
- **`ffmpeg`** hanya dipanggil sebagai perintah eksternal melalui
  `ffmpeg-python` (Apache-2.0). MacScribe tidak membundel, melakukan
  tautan statis, atau memodifikasi FFmpeg; pengguna harus memasangnya
  secara terpisah. FFmpeg sendiri didistribusikan di bawah LGPL atau
  GPL tergantung pada konfigurasi build, dan ketentuan lisensinya
  berlaku terhadap instalasi FFmpeg pengguna secara independen dari
  proyek ini.
