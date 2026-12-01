"""Input discovery, output path mapping, and skip logic."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp3",
        ".wav",
        ".m4a",
        ".aac",
        ".flac",
        ".ogg",
        ".opus",
        ".wma",
        ".mp4",
        ".mkv",
        ".avi",
        ".mov",
        ".webm",
        ".flv",
        ".wmv",
        ".ts",
    }
)


@dataclass(frozen=True)
class FileTask:
    """Represents a single media file and its target transcript paths."""

    input_path: Path
    output_path: Path
    part_path: Path


@dataclass(frozen=True)
class DiscoveryResult:
    """Discovered media tasks plus any missing input paths."""

    tasks: list[FileTask]
    missing: list[tuple[Path, str]]


def make_part_path(output_path: Path) -> Path:
    """Return the temporary .part path corresponding to output_path."""
    return output_path.with_name(output_path.name + ".part")


def should_skip(output_path: Path, overwrite: bool = False) -> bool:
    """Return True when a non-empty transcript already exists and overwrite is False."""
    if overwrite:
        return False
    return output_path.is_file() and output_path.stat().st_size > 0


def discover_inputs(
    inputs: Sequence[Path],
    out_dir: Path,
    recursive: bool = False,
) -> DiscoveryResult:
    """Expand files/folders into FileTask items and report missing inputs."""
    tasks: list[FileTask] = []
    missing: list[tuple[Path, str]] = []
    seen_inputs: set[Path] = set()

    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            resolved = path.resolve()
            if resolved in seen_inputs:
                continue
            seen_inputs.add(resolved)
            output_path = out_dir / f"{path.stem}.txt"
            tasks.append(
                FileTask(
                    input_path=path,
                    output_path=output_path,
                    part_path=make_part_path(output_path),
                )
            )
        elif path.is_dir():
            iterator = path.rglob("*") if recursive else path.glob("*")
            candidates = [
                p
                for p in iterator
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            candidates.sort(key=lambda p: str(p.relative_to(path)).lower())
            for file_path in candidates:
                resolved = file_path.resolve()
                if resolved in seen_inputs:
                    continue
                seen_inputs.add(resolved)
                rel = file_path.relative_to(path)
                output_path = out_dir / rel.with_suffix(".txt")
                tasks.append(
                    FileTask(
                        input_path=file_path,
                        output_path=output_path,
                        part_path=make_part_path(output_path),
                    )
                )
        else:
            missing.append((path, "Input path does not exist"))

    return DiscoveryResult(tasks=tasks, missing=missing)
