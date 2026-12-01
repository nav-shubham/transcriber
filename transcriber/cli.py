"""CLI entry point, orchestration, logging, and summary reporting."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from transcriber.benchmark import run_benchmark
from transcriber.engine import (
    DEFAULT_MODELS_DIR,
    get_physical_cores,
    load_model,
    transcribe_file,
)
from transcriber.files import discover_inputs, should_skip
from transcriber.textfmt import load_vocab


def build_parser() -> argparse.ArgumentParser:
    default_threads = get_physical_cores()
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Offline CPU-friendly audio/video to plain-text transcriber.",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        metavar="INPUT",
        help="One or more audio/video files and/or folders.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Scan folders recursively.",
    )
    parser.add_argument(
        "-o",
        "--out",
        default="./transcripts",
        metavar="DIR",
        help="Output folder (default: ./transcripts).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="base",
        metavar="NAME",
        help="Whisper model name (default: base; use base.en/small.en for English-only).",
    )
    parser.add_argument(
        "-l",
        "--language",
        default="auto",
        metavar="LANG",
        help="Language code (e.g. en, hi, mr, es, zh) or 'auto' to auto-detect (default: auto).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        metavar="N",
        help="Beam size for decoding (default: 1).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        metavar="N",
        help=f"CPU threads (default: {default_threads} physical cores).",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=1.5,
        metavar="SECONDS",
        help="Pause threshold in seconds for paragraph breaks (default: 1.5).",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional text file of names/jargon used as initial_prompt.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo files that already have a non-empty transcript.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        metavar="FILE",
        help="Run a 120s speed benchmark with base.en and small.en.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("transcriber.log"),
        metavar="FILE",
        help="Log file path (default: transcriber.log).",
    )
    return parser


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("transcriber")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    return logger


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.benchmark is not None:
        return run_benchmark(
            sample_path=args.benchmark,
            threads=args.threads,
            beam_size=args.beam_size,
            models_dir=DEFAULT_MODELS_DIR,
        )

    if not args.inputs:
        parser.error("Provide at least one INPUT file/folder, or use --benchmark FILE.")

    initial_prompt: str | None = None
    if args.vocab is not None:
        if not args.vocab.is_file():
            parser.error(f"Vocab file not found: {args.vocab}")
        initial_prompt = load_vocab(args.vocab)

    out_dir = Path(args.out)
    discovery = discover_inputs([Path(p) for p in args.inputs], out_dir, recursive=args.recursive)

    logger = _setup_logger(args.log)
    done_count = 0
    skipped_count = 0
    failed: list[tuple[Path, str]] = list(discovery.missing)

    for missing_path, reason in discovery.missing:
        print(f"FAILED: {missing_path} ({reason})")
        logger.error("FAIL %s | %s", missing_path, reason)

    pending_tasks = []
    for task in discovery.tasks:
        if should_skip(task.output_path, overwrite=args.overwrite):
            print(f"{task.input_path.name}: skipped (already done)")
            logger.info("SKIP %s -> %s (already done)", task.input_path, task.output_path)
            skipped_count += 1
        else:
            pending_tasks.append(task)

    if not pending_tasks:
        print(f"\nSummary: done={done_count}, skipped={skipped_count}, failed={len(failed)}")
        return 1 if failed else 0

    try:
        model = load_model(args.model, models_dir=DEFAULT_MODELS_DIR, threads=args.threads)
    except KeyboardInterrupt:
        print("\nInterrupted while loading model. Exiting cleanly.")
        return 130
    except Exception as exc:
        print(f"Error loading model '{args.model}': {exc}", file=sys.stderr)
        logger.error("MODEL_LOAD_FAIL %s | %s", args.model, exc)
        return 1

    def warn(msg: str) -> None:
        print(msg, flush=True)
        logger.warning("%s", msg)

    interrupted = False
    for task in pending_tasks:
        logger.info("START %s -> %s", task.input_path, task.output_path)
        try:
            duration, elapsed, detected_lang, lang_prob = transcribe_file(
                model=model,
                input_path=task.input_path,
                part_path=task.part_path,
                output_path=task.output_path,
                beam_size=args.beam_size,
                pause=args.pause,
                language=args.language,
                initial_prompt=initial_prompt,
                warn_fn=warn,
            )
            done_count += 1
            lang_info = f"{detected_lang} ({lang_prob:.0%})" if detected_lang else args.language
            logger.info(
                "END %s | lang=%s | duration=%.1fs | time=%.1fs",
                task.input_path,
                lang_info,
                duration,
                elapsed,
            )
        except KeyboardInterrupt:
            interrupted = True
            logger.warning("INTERRUPTED %s (kept partial file: %s)", task.input_path, task.part_path)
            print(
                f"\nInterrupted during '{task.input_path.name}'. "
                f"Kept partial file: {task.part_path}"
            )
            break
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            failed.append((task.input_path, reason))
            print(f"FAILED: {task.input_path.name} ({reason})")
            logger.error("FAIL %s | %s", task.input_path, reason)

    print(f"\nSummary: done={done_count}, skipped={skipped_count}, failed={len(failed)}")
    if failed:
        print("Failed files:")
        for path, reason in failed:
            print(f"  - {path}: {reason}")

    if interrupted:
        return 130
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
