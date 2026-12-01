"""Model loading, PyAV/ffmpeg audio decoding, and faster-whisper transcription."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes
import io
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import av
from faster_whisper import WhisperModel
from huggingface_hub.errors import LocalEntryNotFoundError
import numpy as np
from tqdm import tqdm

from transcriber.textfmt import ParagraphFormatter

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
THREE_HOURS_SECONDS = 3 * 3600
SAMPLE_RATE = 16000

MODEL_SIZE_HINTS = {
    "tiny.en": "~75 MB",
    "tiny": "~75 MB",
    "base.en": "~150 MB",
    "base": "~150 MB",
    "small.en": "~500 MB",
    "small": "~500 MB",
    "medium.en": "~1.5 GB",
    "medium": "~1.5 GB",
}


class _SystemLogicalProcessorInformation(ctypes.Structure):
    _fields_ = [
        ("ProcessorMask", ctypes.c_size_t),
        ("Relationship", ctypes.c_uint32),
        ("Reserved", ctypes.c_uint64 * 2),
    ]


def get_physical_cores() -> int:
    """Return physical CPU core count on Windows, falling back to os.cpu_count()."""
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            buf_len = wintypes.DWORD(0)
            kernel32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                entry_size = ctypes.sizeof(_SystemLogicalProcessorInformation)
                count = buf_len.value // entry_size
                buf = (_SystemLogicalProcessorInformation * count)()
                if kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(buf_len)):
                    # Relationship == 0 is RelationProcessorCore
                    cores = sum(1 for item in buf if item.Relationship == 0)
                    if cores > 0:
                        return cores
        except Exception:
            pass
    return os.cpu_count() or 1


def load_model(
    model_name: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
    threads: int | None = None,
) -> WhisperModel:
    """Load a Whisper model offline first; download once only if not cached."""
    models_dir.mkdir(parents=True, exist_ok=True)
    cpu_threads = threads if threads and threads > 0 else get_physical_cores()

    try:
        return WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            download_root=str(models_dir),
            local_files_only=True,
        )
    except (LocalEntryNotFoundError, FileNotFoundError):
        size_hint = MODEL_SIZE_HINTS.get(model_name, "~500 MB")
        print(
            f"Downloading model '{model_name}' once, {size_hint}, needs internet...",
            flush=True,
        )
        return WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            download_root=str(models_dir),
            local_files_only=False,
        )


def probe_duration_seconds(file_path: Path) -> float | None:
    """Inspect container metadata for audio duration without decoding audio."""
    try:
        with av.open(str(file_path), mode="r") as container:
            if container.duration is not None:
                return float(container.duration / av.time_base)
            for stream in container.streams.audio:
                if stream.duration is not None and stream.time_base is not None:
                    return float(stream.duration * stream.time_base)
    except Exception:
        return None
    return None


def convert_to_wav_ffmpeg(
    input_path: Path,
    wav_path: Path,
    max_seconds: float | None = None,
) -> None:
    """Convert media file to 16 kHz mono PCM WAV using system ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "PyAV could not decode this file and 'ffmpeg' was not found on PATH."
        )

    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    if max_seconds is not None:
        cmd.extend(["-t", str(max_seconds)])
    cmd.extend(
        [
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size == 0:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise RuntimeError(f"ffmpeg conversion failed: {detail}")


def _read_wav_as_float32(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def decode_audio_prefix(input_path: Path, max_seconds: float = 120.0) -> np.ndarray:
    """Decode up to max_seconds of 16 kHz mono float32 audio via PyAV or ffmpeg."""
    max_samples = int(max_seconds * SAMPLE_RATE)
    max_bytes = max_samples * 2  # int16 = 2 bytes

    try:
        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=SAMPLE_RATE,
        )
        raw_buffer = io.BytesIO()
        with av.open(str(input_path), mode="r") as container:
            if not container.streams.audio:
                raise RuntimeError("No audio stream found.")
            frames = container.decode(audio=0)
            while True:
                try:
                    frame = next(frames)
                except StopIteration:
                    break
                except av.error.InvalidDataError:
                    continue
                for resampled in resampler.resample(frame):
                    raw_buffer.write(resampled.to_ndarray().tobytes())
                if raw_buffer.tell() >= max_bytes:
                    break
            if raw_buffer.tell() < max_bytes:
                for resampled in resampler.resample(None):
                    raw_buffer.write(resampled.to_ndarray().tobytes())

        data = raw_buffer.getvalue()[:max_bytes]
        if data:
            return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        pass

    with tempfile.TemporaryDirectory(prefix="transcribe_bench_") as tmp_dir:
        wav_path = Path(tmp_dir) / "prefix.wav"
        convert_to_wav_ffmpeg(input_path, wav_path, max_seconds=max_seconds)
        return _read_wav_as_float32(wav_path)[:max_samples]


def _warn_if_long(duration: float | None, file_name: str, warn_fn: Callable[[str], None] | None) -> None:
    if duration is not None and duration > THREE_HOURS_SECONDS and warn_fn is not None:
        est_mb = int((duration / 3600.0) * 230)
        warn_fn(
            f"Warning: '{file_name}' is {duration / 3600.0:.1f} hours long "
            f"(~{est_mb} MB RAM needed for decoded audio); attempting anyway."
        )


def _stream_segments_to_part(
    segments,
    total_duration: float | None,
    file_label: str,
    part_path: Path,
    pause: float,
) -> float:
    """Consume segments lazily, write formatted paragraphs to part_path, return wall seconds."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = ParagraphFormatter(pause_threshold=pause)
    wrote_any = False
    last_pos = 0.0
    t0 = time.perf_counter()
    pbar_total = round(total_duration, 1) if total_duration and total_duration > 0 else None

    with (
        part_path.open("w", encoding="utf-8", newline="\n") as fh,
        tqdm(
            total=pbar_total,
            desc=file_label,
            unit="s",
            ascii=True,
            dynamic_ncols=True,
            disable=False,
            mininterval=0.5,
        ) as pbar,
    ):
        for seg in segments:
            paragraphs = formatter.feed(seg.start, seg.end, seg.text)
            for para in paragraphs:
                if wrote_any:
                    fh.write("\n\n")
                fh.write(para)
                wrote_any = True
            if paragraphs:
                fh.flush()

            if pbar_total is not None:
                pos = min(float(seg.end), pbar_total)
                delta = max(0.0, pos - last_pos)
                if delta > 0:
                    pbar.update(delta)
                    last_pos += delta
            else:
                last_pos = max(last_pos, float(seg.end))

            elapsed = time.perf_counter() - t0
            if elapsed > 0 and last_pos > 0:
                pbar.set_postfix_str(f"{last_pos / elapsed:.2f}x realtime", refresh=False)

        tail = formatter.finish()
        if tail:
            if wrote_any:
                fh.write("\n\n")
            fh.write(tail)
            wrote_any = True
        if wrote_any:
            fh.write("\n")
        fh.flush()

        if pbar_total is not None and pbar_total > last_pos:
            pbar.update(pbar_total - last_pos)
        elapsed = time.perf_counter() - t0
        processed = pbar_total if pbar_total is not None else last_pos
        if elapsed > 0 and processed > 0:
            pbar.set_postfix_str(f"{processed / elapsed:.2f}x realtime")

    return time.perf_counter() - t0


def transcribe_file(
    model: WhisperModel,
    input_path: Path,
    part_path: Path,
    output_path: Path,
    beam_size: int = 1,
    pause: float = 1.5,
    language: str | None = None,
    initial_prompt: str | None = None,
    warn_fn: Callable[[str], None] | None = None,
) -> tuple[float, float, str | None, float]:
    """Transcribe input_path via PyAV (with ffmpeg WAV fallback) into output_path.

    Returns (audio_duration_seconds, wall_seconds, detected_language, language_probability).
    """
    probed_duration = probe_duration_seconds(input_path)
    _warn_if_long(probed_duration, input_path.name, warn_fn)

    lang_arg = None if (language is None or language.lower() == "auto") else language
    if not model.model.is_multilingual:
        if lang_arg and lang_arg != "en" and warn_fn is not None:
            warn_fn(
                f"Warning: '{input_path.name}' uses an English-only model (.en); "
                f"ignoring --language {lang_arg} and using 'en'."
            )
        lang_arg = "en"

    transcribe_kwargs = {
        "language": lang_arg,
        "beam_size": beam_size,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "initial_prompt": initial_prompt or None,
    }

    try:
        segments, info = model.transcribe(str(input_path), **transcribe_kwargs)
        duration = float(info.duration) if info.duration else (probed_duration or 0.0)
        if probed_duration is None:
            _warn_if_long(duration, input_path.name, warn_fn)
        wall_seconds = _stream_segments_to_part(
            segments,
            total_duration=duration if duration > 0 else None,
            file_label=input_path.name,
            part_path=part_path,
            pause=pause,
        )
    except KeyboardInterrupt:
        raise
    except Exception as pyav_exc:
        if warn_fn is not None:
            warn_fn(
                f"PyAV failed on '{input_path.name}' ({pyav_exc}); trying ffmpeg fallback..."
            )
        with tempfile.TemporaryDirectory(prefix="transcribe_wav_") as tmp_dir:
            wav_path = Path(tmp_dir) / "audio.wav"
            convert_to_wav_ffmpeg(input_path, wav_path)
            segments, info = model.transcribe(str(wav_path), **transcribe_kwargs)
            duration = float(info.duration) if info.duration else (probed_duration or 0.0)
            if probed_duration is None:
                _warn_if_long(duration, input_path.name, warn_fn)
            wall_seconds = _stream_segments_to_part(
                segments,
                total_duration=duration if duration > 0 else None,
                file_label=input_path.name,
                part_path=part_path,
                pause=pause,
            )

    part_path.replace(output_path)
    detected_lang = getattr(info, "language", None)
    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    return duration, wall_seconds, detected_lang, lang_prob
