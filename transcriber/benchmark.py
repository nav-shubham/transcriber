"""CPU speed benchmark using the first 120 seconds of a sample media file."""

from __future__ import annotations

from pathlib import Path
import time

from transcriber.engine import (
    DEFAULT_MODELS_DIR,
    SAMPLE_RATE,
    decode_audio_prefix,
    load_model,
)

BENCHMARK_MODELS = ("base.en", "small.en")
BENCHMARK_SECONDS = 120.0


def run_benchmark(
    sample_path: Path,
    threads: int,
    beam_size: int = 1,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> int:
    """Benchmark base.en and small.en on the first 120 seconds of sample_path."""
    if not sample_path.is_file():
        print(f"Error: benchmark file not found: {sample_path}")
        return 1

    print(f"Decoding up to {int(BENCHMARK_SECONDS)}s from '{sample_path.name}'...")
    try:
        audio = decode_audio_prefix(sample_path, max_seconds=BENCHMARK_SECONDS)
    except Exception as exc:
        print(f"Error decoding '{sample_path}': {exc}")
        return 1

    audio_duration = len(audio) / float(SAMPLE_RATE)
    if audio_duration <= 0:
        print(f"Error: '{sample_path}' contains no decodable audio.")
        return 1

    print(
        f"Decoded {audio_duration:.1f}s of audio. Running CPU benchmark "
        f"(threads={threads}, beam_size={beam_size})..."
    )

    for model_name in BENCHMARK_MODELS:
        model = load_model(model_name, models_dir=models_dir, threads=threads)
        t0 = time.perf_counter()
        segments, _ = model.transcribe(
            audio,
            language="en",
            beam_size=beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        for _ in segments:
            pass
        elapsed = time.perf_counter() - t0
        speed = audio_duration / elapsed if elapsed > 0 else 0.0
        hour_minutes = (60.0 / speed) if speed > 0 else float("inf")
        print(
            f"{model_name}: {elapsed:.1f}s for {audio_duration:.1f}s audio "
            f"({speed:.2f}x realtime, a 1-hour file would take about {hour_minutes:.0f} min)"
        )

    return 0
