from pathlib import Path
import struct
import wave

import numpy as np

from transcriber import cli
from transcriber.engine import SAMPLE_RATE, decode_audio_prefix


def _write_silence_wav(path: Path, seconds: float = 1.0) -> None:
    num_samples = int(seconds * SAMPLE_RATE)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(struct.pack("<" + "h" * num_samples, *([0] * num_samples)))


def test_cli_missing_input_returns_nonzero(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mp3"
    log_path = tmp_path / "test.log"
    code = cli.main([str(missing), "-o", str(tmp_path / "out"), "--log", str(log_path)])
    assert code == 1
    assert "FAIL" in log_path.read_text(encoding="utf-8")


def test_cli_benchmark_missing_file_returns_nonzero(tmp_path: Path) -> None:
    code = cli.main(["--benchmark", str(tmp_path / "missing.mp4")])
    assert code == 1


def test_decode_audio_prefix_truncates_to_max_seconds(tmp_path: Path) -> None:
    wav_path = tmp_path / "two_sec.wav"
    _write_silence_wav(wav_path, seconds=2.0)

    audio = decode_audio_prefix(wav_path, max_seconds=0.5)
    assert audio.dtype == np.float32
    assert len(audio) <= int(0.5 * SAMPLE_RATE) + 1024
    assert len(audio) > 0


def test_parser_defaults_to_multilingual_auto_detect() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["sample.mp4"])
    assert args.model == "base"
    assert args.language == "auto"

    args_hi = parser.parse_args(["sample.mp4", "-l", "hi", "-m", "small"])
    assert args_hi.language == "hi"
    assert args_hi.model == "small"
