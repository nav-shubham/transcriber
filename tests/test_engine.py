from pathlib import Path
import struct
from types import SimpleNamespace
import wave

import pytest

from transcriber import engine


def _write_pcm_wav(path: Path, seconds: float) -> None:
    num_samples = int(seconds * engine.SAMPLE_RATE)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(engine.SAMPLE_RATE)
        wf.writeframes(struct.pack("<" + "h" * num_samples, *([0] * num_samples)))


def test_split_audio_to_wav_chunks_caps_chunk_duration(tmp_path: Path) -> None:
    src = tmp_path / "long.wav"
    _write_pcm_wav(src, seconds=5.0)

    chunks = engine.split_audio_to_wav_chunks(src, tmp_path / "chunks", chunk_seconds=2.0)
    assert len(chunks) == 3
    assert [round(dur, 2) for _, dur, _ in chunks] == [2.0, 2.0, 1.0]
    assert [round(off, 2) for _, _, off in chunks] == [0.0, 2.0, 4.0]
    for path, dur, _ in chunks:
        assert path.is_file()
        assert dur <= 2.0


def test_split_audio_falls_back_to_ffmpeg_when_pyav_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "broken.mkv"
    src.write_bytes(b"not-real")
    chunk_dir = tmp_path / "chunks"

    def fake_pyav(*_args, **_kwargs):
        raise RuntimeError("pyav decode failed")

    def fake_ffmpeg(_input: Path, out_dir: Path, chunk_seconds: float):
        c0 = out_dir / "chunk_0000.wav"
        c1 = out_dir / "chunk_0001.wav"
        _write_pcm_wav(c0, seconds=1.5)
        _write_pcm_wav(c1, seconds=0.5)
        return [c0, c1]

    monkeypatch.setattr(engine, "_split_via_pyav", fake_pyav)
    monkeypatch.setattr(engine, "_split_via_ffmpeg", fake_ffmpeg)

    warnings: list[str] = []
    chunks = engine.split_audio_to_wav_chunks(
        src, chunk_dir, chunk_seconds=1.5, warn_fn=warnings.append
    )
    assert len(chunks) == 2
    assert len(warnings) == 1
    assert "ffmpeg fallback" in warnings[0]


def test_transcribe_file_splits_long_files_and_stitches_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "lecture.wav"
    _write_pcm_wav(src, seconds=4.5)
    out = tmp_path / "lecture.txt"
    part = tmp_path / "lecture.txt.part"

    monkeypatch.setattr(engine, "MAX_SINGLE_FILE_SECONDS", 2.0)
    monkeypatch.setattr(engine, "CHUNK_DURATION_SECONDS", 1.5)

    seen_calls: list[tuple[str, str | None]] = []

    class FakeModel:
        model = SimpleNamespace(is_multilingual=True)

        def transcribe(self, audio_path: str, **kwargs):
            seen_calls.append((Path(audio_path).name, kwargs.get("language")))
            idx = len(seen_calls) - 1
            seg = SimpleNamespace(start=0.1, end=1.0, text=f" Chunk {idx}.")
            info = SimpleNamespace(duration=1.5, language="hi", language_probability=0.95)
            return iter([seg]), info

    warnings: list[str] = []
    dur, _, lang, prob = engine.transcribe_file(
        model=FakeModel(),
        input_path=src,
        part_path=part,
        output_path=out,
        pause=1.5,
        language="auto",
        warn_fn=warnings.append,
    )

    # 4.5s split into 1.5s chunks -> 3 chunk files, never the original file directly
    assert [name for name, _ in seen_calls] == ["chunk_0000.wav", "chunk_0001.wav", "chunk_0002.wav"]
    # Chunk 0 auto-detects (None); chunks 1-2 lock to detected 'hi'
    assert [lang_arg for _, lang_arg in seen_calls] == [None, "hi", "hi"]
    assert round(dur, 1) == 4.5
    assert lang == "hi"
    assert prob == 0.95
    assert not part.exists()
    assert out.read_text(encoding="utf-8") == "Chunk 0. Chunk 1. Chunk 2.\n"
    assert any("Splitting 'lecture.wav'" in w for w in warnings)


def test_transcribe_file_does_not_split_short_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "short.wav"
    _write_pcm_wav(src, seconds=1.0)
    out = tmp_path / "short.txt"
    part = tmp_path / "short.txt.part"

    monkeypatch.setattr(engine, "MAX_SINGLE_FILE_SECONDS", 2.0)
    seen_paths: list[str] = []

    class FakeModel:
        model = SimpleNamespace(is_multilingual=True)

        def transcribe(self, audio_path: str, **_kwargs):
            seen_paths.append(Path(audio_path).name)
            seg = SimpleNamespace(start=0.0, end=0.8, text=" Hello.")
            info = SimpleNamespace(duration=1.0, language="en", language_probability=0.99)
            return iter([seg]), info

    engine.transcribe_file(
        model=FakeModel(),
        input_path=src,
        part_path=part,
        output_path=out,
    )
    assert seen_paths == ["short.wav"]
    assert out.read_text(encoding="utf-8") == "Hello.\n"
