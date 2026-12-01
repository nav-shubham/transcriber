from pathlib import Path
from types import SimpleNamespace

from transcriber.textfmt import ParagraphFormatter, format_segments, load_vocab


def _seg(start: float, end: float, text: str) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, text=text)


def test_pause_triggers_new_paragraph() -> None:
    segments = [
        _seg(0.0, 2.0, " First sentence."),
        _seg(2.5, 4.0, " Same paragraph."),
        _seg(6.0, 8.0, " After a long pause."),
    ]
    out = format_segments(segments, pause=1.5)
    assert out == "First sentence. Same paragraph.\n\nAfter a long pause.\n"


def test_pause_at_exact_threshold_does_not_split() -> None:
    segments = [
        _seg(0.0, 2.0, "Part one."),
        _seg(3.5, 5.0, "Part two."),
    ]
    out = format_segments(segments, pause=1.5)
    assert out == "Part one. Part two.\n"


def test_length_and_sentence_ending_triggers_new_paragraph() -> None:
    long_text = "A" * 600 + "."
    segments = [
        _seg(0.0, 5.0, " " + long_text),
        _seg(5.1, 7.0, " Next paragraph starts here."),
    ]
    out = format_segments(segments, pause=1.5, max_chars=600)
    assert out == f"{long_text}\n\nNext paragraph starts here.\n"


def test_length_without_sentence_ending_waits_for_punctuation() -> None:
    chunk_no_punct = "B" * 610
    segments = [
        _seg(0.0, 5.0, chunk_no_punct),
        _seg(5.1, 6.0, "finishes here?"),
        _seg(6.1, 7.0, "New paragraph."),
    ]
    out = format_segments(segments, pause=1.5, max_chars=600)
    assert out == f"{chunk_no_punct} finishes here?\n\nNew paragraph.\n"


def test_streaming_formatter_emits_incrementally() -> None:
    fmt = ParagraphFormatter(pause_threshold=1.5, max_chars=600)
    assert fmt.feed(0.0, 1.0, " Hello") == []
    assert fmt.feed(3.0, 4.0, " World") == ["Hello"]
    assert fmt.finish() == "World"


def test_empty_segments_produce_empty_string() -> None:
    assert format_segments([_seg(0.0, 1.0, "   ")]) == ""


def test_load_vocab_joins_and_truncates(tmp_path: Path) -> None:
    vocab_file = tmp_path / "vocab.txt"
    entries = [f"TermNumber{i:03d}" for i in range(100)]
    vocab_file.write_text("# comment\n\n" + "\n".join(entries), encoding="utf-8")

    prompt = load_vocab(vocab_file, max_chars=800)
    assert len(prompt) <= 800
    assert prompt.startswith("TermNumber000, TermNumber001")
    assert not prompt.endswith(",")
