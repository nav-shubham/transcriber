> **Archived.** Replaced by the Rust version: [nav-shubham/transcriber-rs](https://github.com/nav-shubham/transcriber-rs).

# Offline Audio/Video Transcriber

Offline, CPU-friendly Windows CLI tool that converts English audio and video files into plain-text transcripts using `faster-whisper` (CTranslate2). No GUI, no cloud APIs, no telemetry.

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Run a speed benchmark on a sample file first to pick the right model for your CPU:
   ```bash
   uv run transcribe --benchmark sample.mp4
   ```

## Usage

```bash
# Single file (outputs to ./transcripts/lecture.txt)
uv run transcribe lecture.mp4

# Multiple files or a folder
uv run transcribe ./recordings -o ./transcripts

# Recursive folder scan (mirrors subfolder structure)
uv run transcribe ./lectures --recursive -o ./transcripts

# Use a custom vocabulary / jargon list for names and acronyms
uv run transcribe lecture.mp4 --vocab vocab.example.txt

# Choose a faster or more accurate model
uv run transcribe lecture.mp4 -m base.en
uv run transcribe lecture.mp4 -m small.en
```

### Options

- `INPUT [INPUT ...]` — one or more audio/video files or folders (`mp3`, `wav`, `m4a`, `aac`, `flac`, `ogg`, `opus`, `wma`, `mp4`, `mkv`, `avi`, `mov`, `webm`, `flv`, `wmv`, `ts`)
- `--recursive` — scan subfolders recursively
- `-o, --out DIR` — output folder (default: `./transcripts`)
- `-m, --model NAME` — Whisper model (default: `base` for multilingual + 4 GB RAM compatibility; also `tiny`, `small`, `medium`, or English-only `tiny.en`, `base.en`, `small.en`, `medium.en`)
- `-l, --language LANG` — spoken language code (`en`, `hi`, `mr`, `es`, `zh`, etc.) or `auto` to auto-detect from the first 30 seconds (default: `auto`)
- `--beam-size N` — beam size (default: `1` for speed on old CPUs; higher is more accurate but slower)
- `--threads N` — CPU threads (default: number of physical cores)
- `--pause SECONDS` — silence gap threshold to start a new paragraph (default: `1.5`)
- `--vocab FILE` — text file of names/jargon passed as `initial_prompt`
- `--overwrite` — re-transcribe files that already have a non-empty `.txt` output
- `--benchmark FILE` — test `base.en` and `small.en` on the first 120 seconds without writing a transcript
- `--log FILE` — log file path (default: `transcriber.log`)

## Model Choice Guidance

- **`base`** (~150 MB, default): Multilingual (English, Hindi, Marathi, Spanish, Chinese, etc.) and fits comfortably on 4 GB RAM PCs.
- **`base.en`** (~150 MB): Best for speed on older CPU-only PCs when audio is English-only.
- **`small` / `small.en`** (~500 MB): Higher accuracy for accented, noisy, or regional-language audio (may fail with `mkl_malloc: failed to allocate memory` on 4 GB RAM systems with low free memory).
- **`tiny` / `tiny.en`** (~75 MB): Fastest, use only if `base` is too slow.
- **`medium` / `medium.en`** (~1.5 GB): Higher accuracy, usually too slow/heavy for 4 GB RAM CPU-only machines.

Models are downloaded once into `./models` (`local_files_only=True` is always used afterward so no network requests are made).

Files longer than **17 minutes** are automatically split into temporary **15-minute** (`< 17 min`) 16 kHz mono WAV chunks during transcription to keep RAM usage low on 4–8 GB systems, then stitched seamlessly into one `.txt` transcript.

## Troubleshooting

### Immediate crash (`Illegal instruction` / exit code `-1073741795`) on an old CPU

CTranslate2 (`faster-whisper`) requires **AVX2** instructions on most prebuilt wheels. Older CPUs (e.g., Intel Ivy Bridge / Sandy Bridge or older Pentium/Celeron/AMD FX chips) lack AVX2 and may crash immediately.

**Fallback: `whisper.cpp`** (included locally in `./whisper-cpp/` if present, which ships SSE4.2 / generic x64 builds):

```powershell
.\whisper-cpp\Release\whisper-cli.exe -m .\whisper-cpp\models\ggml-base.bin -f audio.wav -otxt
```

(If your file is not a 16 kHz WAV, convert it first with `ffmpeg -i input.mp4 -ar 16000 -ac 1 -c:a pcm_s16le audio.wav`.)
