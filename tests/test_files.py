from pathlib import Path

from transcriber.files import discover_inputs, make_part_path, should_skip


def test_discover_folder_non_recursive_and_recursive(tmp_path: Path) -> None:
    in_dir = tmp_path / "media"
    sub_dir = in_dir / "week 1"
    sub_dir.mkdir(parents=True)

    root_mp3 = in_dir / "intro.MP3"
    sub_mp4 = sub_dir / "lecture 01.mp4"
    ignored = in_dir / "notes.txt"
    root_mp3.write_bytes(b"mp3")
    sub_mp4.write_bytes(b"mp4")
    ignored.write_text("ignore me", encoding="utf-8")

    out_dir = tmp_path / "transcripts"

    non_rec = discover_inputs([in_dir], out_dir, recursive=False)
    assert non_rec.missing == []
    assert len(non_rec.tasks) == 1
    assert non_rec.tasks[0].input_path == root_mp3
    assert non_rec.tasks[0].output_path == out_dir / "intro.txt"
    assert non_rec.tasks[0].part_path == out_dir / "intro.txt.part"

    rec = discover_inputs([in_dir], out_dir, recursive=True)
    assert rec.missing == []
    assert len(rec.tasks) == 2
    outputs = {t.output_path for t in rec.tasks}
    assert outputs == {
        out_dir / "intro.txt",
        out_dir / "week 1" / "lecture 01.txt",
    }


def test_discover_deduplicates_and_reports_missing(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"wav")
    missing_path = tmp_path / "does_not_exist.mp3"
    out_dir = tmp_path / "out"

    res = discover_inputs([audio, tmp_path, missing_path], out_dir, recursive=False)
    assert len(res.tasks) == 1
    assert res.tasks[0].input_path == audio
    assert len(res.missing) == 1
    assert res.missing[0][0] == missing_path


def test_skip_logic_checks_non_empty_and_overwrite(tmp_path: Path) -> None:
    out_file = tmp_path / "lecture.txt"
    assert should_skip(out_file, overwrite=False) is False

    out_file.write_text("", encoding="utf-8")
    assert should_skip(out_file, overwrite=False) is False

    out_file.write_text("Hello world.\n", encoding="utf-8")
    assert should_skip(out_file, overwrite=False) is True
    assert should_skip(out_file, overwrite=True) is False


def test_make_part_path(tmp_path: Path) -> None:
    out = tmp_path / "a.b.txt"
    assert make_part_path(out) == tmp_path / "a.b.txt.part"
