# MacScribe

*अन्य भाषाओं में पढ़ें: [English](./README.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [中文](./README.zh.md) | [Bahasa Indonesia](./README.id.md).*

Apple Silicon के लिए MLX Whisper आधारित वीडियो ट्रांसक्रिप्शन टूल।

MacScribe आपके Mac पर OpenAI Whisper के [MLX](https://github.com/ml-explore/mlx)
पोर्ट का उपयोग करके ऑडियो और वीडियो फ़ाइलों का स्थानीय (लोकल) ट्रांसक्रिप्शन
करता है। इसमें तीन इंटरफ़ेस शामिल हैं: बैच CLI, माइक्रोफ़ोन रीयल-टाइम CLI, और
Streamlit वेब UI।

## विशेषताएँ

- `mlx-whisper` द्वारा संचालित तेज़ ऑन-डिवाइस ट्रांसक्रिप्शन (Apple Silicon
  के लिए अनुकूलित)।
- एक ही कोर साझा करने वाले तीन इंटरफ़ेस:
  - `macscribe` — फ़ाइलों (वीडियो और ऑडियो) के लिए बैच CLI।
  - `macscribe-realtime` — माइक्रोफ़ोन इनपुट को रीयल-टाइम में ट्रांसक्राइब
    करने वाला CLI।
  - `macscribe-web` — Streamlit वेब UI।
- कई आउटपुट प्रारूप: `txt`, `srt`, `vtt`, `json`।
- स्ट्रीमिंग के लिए `onnxruntime` के माध्यम से Voice Activity Detection
  (VAD)।
- स्वचालित भाषा पहचान, तथा मैन्युअल सेटिंग का विकल्प (जैसे `--language en`,
  `--language ja`)।
- Whisper मॉडल आकार चुनने योग्य।

## आवश्यकताएँ

- Apple Silicon (M1 / M2 / M3 / M4) पर macOS।
- Python 3.11 या उससे अधिक।
- निर्भरताओं और लॉन्चर स्क्रिप्ट के लिए
  [`uv`](https://github.com/astral-sh/uv)।
- `PATH` में उपलब्ध `ffmpeg` (मीडिया फ़ाइलों को डिकोड करने के लिए)।

यदि `ffmpeg` स्थापित नहीं है तो Homebrew से इंस्टॉल करें:

```bash
brew install ffmpeg
```

## स्थापना

```bash
uv sync
```

यह कमांड `.venv` बनाएगा और `pyproject.toml` में घोषित सभी रनटाइम निर्भरताएँ
स्थापित करेगा।

विकास उपकरणों (`pytest`, `ruff`, `mypy`) के लिए:

```bash
uv sync --extra dev
```

## उपयोग

रिपॉज़िटरी रूट में मौजूद तीन लॉन्चर स्क्रिप्ट केवल `uv run` के माध्यम से सही
एंट्रीपॉइंट पर अग्रेषित (forward) करती हैं।

### बैच CLI

```bash
# बुनियादी उपयोग
./macscribe input.mp4

# मॉडल और भाषा निर्दिष्ट करें
./macscribe input.mp4 --model medium --language ja

# एक साथ कई आउटपुट प्रारूप
./macscribe input.mp4 --format txt --format srt --format vtt

# एक साथ कई फ़ाइलें संसाधित करें
./macscribe video1.mp4 video2.mp4 audio.mp3

# आउटपुट डायरेक्टरी निर्दिष्ट करें (डिफ़ॉल्ट: ./output)
./macscribe input.mp4 --output ./subtitles

# उपलब्ध विकल्प देखें
./macscribe --help
./macscribe --list-models
./macscribe --list-languages
```

### रीयल-टाइम CLI

माइक्रोफ़ोन इनपुट को रीयल-टाइम में ट्रांसक्राइब करें:

```bash
./macscribe-realtime
```

### वेब UI

Streamlit ऐप्लिकेशन शुरू करें:

```bash
./macscribe-web
```

## परियोजना संरचना

```
macscribe/
├── macscribe              # बैच CLI लॉन्चर
├── macscribe-realtime     # रीयल-टाइम CLI लॉन्चर
├── macscribe-web          # Streamlit लॉन्चर
├── pyproject.toml
├── src/
│   └── macscribe/
│       ├── __main__.py
│       ├── cli.py             # बैच CLI एंट्रीपॉइंट
│       ├── realtime_cli.py    # रीयल-टाइम CLI एंट्रीपॉइंट
│       ├── app.py             # Streamlit ऐप्लिकेशन
│       ├── config.py
│       ├── utils.py
│       ├── core/              # transcriber / audio / VAD / streaming / models
│       └── formatters/        # txt / srt / vtt / json
└── tests/
```

## बेंचमार्क

मॉडल आकार के अनुसार प्रदर्शन तुलना यहाँ संकलित है:

- [`BENCHMARK.md`](./BENCHMARK.md) (अंग्रेज़ी)
- [`BENCHMARK.ja.md`](./BENCHMARK.ja.md) (जापानी)

## विकास

```bash
# विकास निर्भरताएँ स्थापित करें
uv sync --extra dev

# परीक्षण
uv run pytest

# Lint
uv run ruff check .

# टाइप-जाँच
uv run mypy src
```

## लाइसेंस

यह परियोजना [Apache License 2.0](./LICENSE) के अंतर्गत वितरित की जाती है।

अतिरिक्त एट्रिब्यूशन (attribution) जानकारी [`NOTICE`](./NOTICE) फ़ाइल में दी गई है,
और निर्भरताओं के विवरण के लिए नीचे "थर्ड-पार्टी सूचनाएँ" अनुभाग देखें।

## थर्ड-पार्टी सूचनाएँ (Third-Party Notices)

MacScribe निम्नलिखित थर्ड-पार्टी सॉफ़्टवेयर पर निर्भर करता है, लेकिन इन्हें इस
रिपॉज़िटरी में **पुनर्वितरित नहीं** किया जाता है:

- [`pyproject.toml`](./pyproject.toml) में घोषित **Python पैकेज**। सभी रनटाइम
  निर्भरताएँ पर्मिसिव ओपन-सोर्स लाइसेंसों (MIT, BSD, Apache-2.0,
  MPL-2.0 इत्यादि) के तहत वितरित हैं। प्रत्येक पैकेज का लाइसेंस पाठ उसके
  अपने वितरण में शामिल होता है; पूर्ण शर्तों के लिए संबंधित अपस्ट्रीम
  परियोजना देखें।
- रनटाइम पर Hugging Face से डाउनलोड किए जाने वाले **मशीन-लर्निंग मॉडल**:
  - [`mlx-community/whisper-*-mlx-8bit`](https://huggingface.co/mlx-community)
    — OpenAI Whisper का MLX / 8-बिट क्वांटाइज़्ड रूपांतरण। मूल Whisper
    मॉडल [MIT License](https://github.com/openai/whisper/blob/main/LICENSE)
    के अंतर्गत प्रकाशित है। किसी अतिरिक्त सूचना के लिए हर मॉडल कार्ड
    अवश्य देखें।
  - [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)
    — Silero VAD का ONNX निर्यात, MIT License के तहत वितरित।
- **`ffmpeg`** को केवल `ffmpeg-python` (Apache-2.0) के माध्यम से बाह्य
  कमांड के रूप में आमंत्रित किया जाता है। MacScribe FFmpeg को न तो
  बंडल करता है, न स्थैतिक रूप से लिंक करता है और न ही उसमें कोई
  परिवर्तन करता है; उपयोगकर्ता को इसे अलग से स्थापित करना होगा।
  FFmpeg स्वयं अपने बिल्ड के अनुसार LGPL या GPL के अंतर्गत वितरित
  होता है, और उसकी लाइसेंस शर्तें उपयोगकर्ता की स्थानीय FFmpeg
  स्थापना पर इस परियोजना से स्वतंत्र रूप से लागू होती हैं।
