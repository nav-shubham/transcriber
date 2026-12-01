"""Model loading, PyAV/ffmpeg audio decoding, chunking, and faster-whisper transcription."""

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
MAX_SINGLE_FILE_SECONDS = 17 * 60
CHUNK_DURATION_SECONDS = 15 * 60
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


def _split_via_pyav(
    input_path: Path,
    out_dir: Path,
    chunk_seconds: float,
) -> list[Path]:
    """Stream-decode input_path with PyAV into <= chunk_seconds 16 kHz mono WAVs."""
    max_chunk_bytes = max(2, int(chunk_seconds * SAMPLE_RATE) * 2)
    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=SAMPLE_RATE,
    )
    chunk_paths: list[Path] = []
    wf: wave.Wave_write | None = None
    bytes_in_chunk = 0

    def _open_next_wav() -> None:
        nonlocal wf, bytes_in_chunk
        if wf is not None:
            wf.close()
        idx = len(chunk_paths)
        path = out_dir / f"chunk_{idx:04d}.wav"
        wf = wave.open(str(path), "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        chunk_paths.append(path)
        bytes_in_chunk = 0

    def _write_pcm(pcm_bytes: bytes) -> None:
        nonlocal bytes_in_chunk
        offset = 0
        total = len(pcm_bytes)
        while offset < total:
            if wf is None or bytes_in_chunk >= max_chunk_bytes:
                _open_next_wav()
            space = max_chunk_bytes - bytes_in_chunk
            slice_end = min(total, offset + space)
            # Keep 2-byte sample alignment for int16 PCM
            if (slice_end - offset) % 2 != 0:
                slice_end -= 1
            if slice_end <= offset:
                _open_next_wav()
                continue
            assert wf is not None
            wf.writeframesraw(pcm_bytes[offset:slice_end])
            bytes_in_chunk += slice_end - offset
            offset = slice_end

    try:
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
                    _write_pcm(resampled.to_ndarray().tobytes())
            for resampled in resampler.resample(None):
                _write_pcm(resampled.to_ndarray().tobytes())
    finally:
        if wf is not None:
            wf.close()

    if not chunk_paths:
        raise RuntimeError("No audio samples decoded.")
    return chunk_paths


def _split_via_ffmpeg(
    input_path: Path,
    out_dir: Path,
    chunk_seconds: float,
) -> list[Path]:
    """Split input_path into <= chunk_seconds 16 kHz mono WAVs using system ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "PyAV could not split this file and 'ffmpeg' was not found on PATH."
        )
    pattern = str(out_dir / "chunk_%04d.wav")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        pattern,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    chunks = sorted(out_dir.glob("chunk_*.wav"))
    if res.returncode != 0 or not chunks:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise RuntimeError(f"ffmpeg chunking failed: {detail}")
    return chunks


def split_audio_to_wav_chunks(
    input_path: Path,
    out_dir: Path,
    chunk_seconds: float = CHUNK_DURATION_SECONDS,
    warn_fn: Callable[[str], None] | None = None,
) -> list[tuple[Path, float, float]]:
    """Split audio into <17 min 16 kHz mono WAV chunks.

    Returns list of (chunk_path, chunk_duration_seconds, offset_seconds).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_chunks = _split_via_pyav(input_path, out_dir, chunk_seconds)
    except KeyboardInterrupt:
        raise
    except Exception as pyav_exc:
        for leftover in out_dir.glob("chunk_*.wav"):
            leftover.unlink(missing_ok=True)
        if warn_fn is not None:
            warn_fn(
                f"PyAV split failed on '{input_path.name}' ({pyav_exc}); trying ffmpeg fallback..."
            )
        raw_chunks = _split_via_ffmpeg(input_path, out_dir, chunk_seconds)

    results: list[tuple[Path, float, float]] = []
    offset = 0.0
    for path in raw_chunks:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or SAMPLE_RATE
        dur = frames / float(rate)
        if dur <= 0:
            path.unlink(missing_ok=True)
            continue
        results.append((path, dur, offset))
        offset += dur

    if not results:
        raise RuntimeError(f"No audio chunks produced for '{input_path.name}'.")
    return results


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


def _warn_if_long(
    duration: float | None,
    file_name: str,
    warn_fn: Callable[[str], None] | None,
) -> None:
    if duration is not None and duration > THREE_HOURS_SECONDS and warn_fn is not None:
        est_mb = int((duration / 3600.0) * 230)
        warn_fn(
            f"Warning: '{file_name}' is {duration / 3600.0:.1f} hours long "
            f"(~{est_mb} MB total decoded audio; processing in <17 min chunks)."
        )


def _stream_chunks_to_part(
    model: WhisperModel,
    chunks: list[tuple[Path, float | None, float]],
    total_duration: float | None,
    file_label: str,
    part_path: Path,
    pause: float,
    transcribe_kwargs: dict[str, object],
) -> tuple[float, float, str | None, float]:
    """Transcribe one or more sequential chunks and write paragraphs to part_path."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = ParagraphFormatter(pause_threshold=pause)
    wrote_any = False
    last_pos = 0.0
    t0 = time.perf_counter()
    pbar_total = round(total_duration, 1) if total_duration and total_duration > 0 else None

    detected_lang: str | None = None
    detected_prob = 0.0
    measured_duration = 0.0
    chunk_kwargs = dict(transcribe_kwargs)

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
        for chunk_path, chunk_dur, offset in chunks:
            segments, info = model.transcribe(str(chunk_path), **chunk_kwargs)
            info_dur = float(getattr(info, "duration", 0.0) or 0.0)
            actual_dur = info_dur or (chunk_dur or 0.0)
            measured_duration = max(measured_duration, offset + actual_dur)

            if pbar_total is None and actual_dur > 0 and len(chunks) == 1:
                pbar_total = round(actual_dur, 1)
                pbar.total = pbar_total
                pbar.refresh()

            if detected_lang is None:
                detected_lang = getattr(info, "language", None)
                detected_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                if chunk_kwargs.get("language") is None and detected_lang and detected_prob >= 0.7:
                    chunk_kwargs["language"] = detected_lang

            for seg in segments:
                global_start = offset + float(seg.start)
                global_end = offset + float(seg.end)
                paragraphs = formatter.feed(global_start, global_end, seg.text)
                for para in paragraphs:
                    if wrote_any:
                        fh.write("\n\n")
                    fh.write(para)
                    wrote_any = True
                if paragraphs:
                    fh.flush()

                if pbar_total is not None:
                    pos = min(global_end, pbar_total)
                    delta = max(0.0, pos - last_pos)
                    if delta > 0:
                        pbar.update(delta)
                        last_pos += delta
                else:
                    last_pos = max(last_pos, global_end)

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

    final_duration = total_duration if total_duration and total_duration > 0 else measured_duration
    return final_duration, time.perf_counter() - t0, detected_lang, detected_prob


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
    """Transcribe input_path (splitting into <17 min chunks if >17 min) into output_path.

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

    transcribe_kwargs: dict[str, object] = {
        "language": lang_arg,
        "beam_size": beam_size,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "initial_prompt": initial_prompt or None,
    }

    needs_split = probed_duration is None or probed_duration > MAX_SINGLE_FILE_SECONDS
    if needs_split:
        if probed_duration is not None and warn_fn is not None:
            est_chunks = int(np.ceil(probed_duration / CHUNK_DURATION_SECONDS))
            warn_fn(
                f"Splitting '{input_path.name}' ({probed_duration / 60.0:.1f} min > 17 min) "
                f"into {est_chunks} chunks (<17 min each)..."
            )
        with tempfile.TemporaryDirectory(prefix="transcribe_chunks_") as tmp_dir:
            chunks = split_audio_to_wav_chunks(
                input_path,
                Path(tmp_dir),
                chunk_seconds=CHUNK_DURATION_SECONDS,
                warn_fn=warn_fn,
            )
            total_dur = sum(dur for _, dur, _ in chunks)
            if probed_duration is None:
                _warn_if_long(total_dur, input_path.name, warn_fn)
            duration, wall_seconds, detected_lang, lang_prob = _stream_chunks_to_part(
                model=model,
                chunks=chunks,
                total_duration=total_dur,
                file_label=input_path.name,
                part_path=part_path,
                pause=pause,
                transcribe_kwargs=transcribe_kwargs,
            )
    else:
        try:
            duration, wall_seconds, detected_lang, lang_prob = _stream_chunks_to_part(
                model=model,
                chunks=[(input_path, probed_duration, 0.0)],
                total_duration=probed_duration,
                file_label=input_path.name,
                part_path=part_path,
                pause=pause,
                transcribe_kwargs=transcribe_kwargs,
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
                duration, wall_seconds, detected_lang, lang_prob = _stream_chunks_to_part(
                    model=model,
                    chunks=[(wav_path, probed_duration, 0.0)],
                    total_duration=probed_duration,
                    file_label=input_path.name,
                    part_path=part_path,
                    pause=pause,
                    transcribe_kwargs=transcribe_kwargs,
                )

    part_path.replace(output_path)
    return duration, wall_seconds, detected_lang, lang_prob
