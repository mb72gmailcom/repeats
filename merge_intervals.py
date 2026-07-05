#!/usr/bin/env python3
"""Merge interval files into per-chromosome BED-like files.

Each input line: chromosome  start  end
  - start inclusive, end exclusive (half-open)
  - Lines with a name starting with 'HLA' are skipped
  - Overlapping or touching intervals on the same chromosome are merged
  - One output file is written per chromosome in the output directory

Input files must already be sorted by (chromosome, start). Gzip-compressed
inputs are supported (e.g. ``*.bed.gz``, or gzip magic bytes for other names).
The merger streams all files line by line via a k-way merge (no full reload or
resort).
"""

from __future__ import annotations

import argparse
import gzip
import heapq
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def parse_line(line: str) -> tuple[str, int, int] | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = line.split()
    if len(parts) < 3:
        return None
    chrom = parts[0].strip()
    if chrom.startswith("HLA"):
        return None
    start = int(parts[1])
    end = int(parts[2])
    if start >= end:
        raise ValueError(f"invalid interval (start >= end): {line}")
    return chrom, start, end


def is_gzip_file(path: Path) -> bool:
    if path.suffixes and path.suffixes[-1] == ".gz":
        return True
    with path.open("rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


@contextmanager
def open_text_file(path: Path):
    if is_gzip_file(path):
        with gzip.open(path, "rt") as fh:
            yield fh
    else:
        with path.open() as fh:
            yield fh


def iter_intervals(path: Path) -> Iterator[tuple[str, int, int]]:
    with open_text_file(path) as fh:
        for lineno, line in enumerate(fh, start=1):
            try:
                parsed = parse_line(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if parsed is not None:
                yield parsed


def validate_sorted(path: Path) -> None:
    """Ensure non-HLA intervals are sorted by (chromosome, start)."""
    prev: tuple[str, int] | None = None
    for chrom, start, _end in iter_intervals(path):
        if prev is not None and (chrom, start) < prev:
            print(f"ERROR: not sorted file: {path}", file=sys.stderr)
            sys.exit(1)
        prev = (chrom, start)


class ChromWriter:
    def __init__(self, out_dir: Path) -> None:
        self._out_dir = out_dir
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._handles: dict[str, object] = {}
        self.interval_count = 0

    def write(self, chrom: str, start: int, end: int) -> None:
        if chrom not in self._handles:
            path = self._out_dir / f"{chrom}.bed"
            self._handles[chrom] = path.open("w")
        handle = self._handles[chrom]
        handle.write(f"{chrom}\t{start}\t{end}\n")
        self.interval_count += 1

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()

    @property
    def file_count(self) -> int:
        return len(self._handles)


def stream_merge(paths: list[Path], out_dir: Path) -> tuple[int, int]:
    """K-way merge of sorted inputs; write merged intervals per chromosome."""
    writer = ChromWriter(out_dir)

    # heap entries: (chrom, start, end, file_index, iterator)
    heap: list[tuple[str, int, int, int, Iterator[tuple[str, int, int]]]] = []
    for file_idx, path in enumerate(paths):
        gen = iter_intervals(path)
        try:
            chrom, start, end = next(gen)
        except StopIteration:
            continue
        heapq.heappush(heap, (chrom, start, end, file_idx, gen))

    current_chrom: str | None = None
    pending_start: int | None = None
    pending_end: int | None = None

    def flush_pending() -> None:
        nonlocal pending_start, pending_end
        if current_chrom is not None and pending_start is not None and pending_end is not None:
            writer.write(current_chrom, pending_start, pending_end)
        pending_start = None
        pending_end = None

    while heap:
        chrom, start, end, file_idx, gen = heapq.heappop(heap)
        try:
            next_chrom, next_start, next_end = next(gen)
            heapq.heappush(heap, (next_chrom, next_start, next_end, file_idx, gen))
        except StopIteration:
            pass

        if current_chrom != chrom:
            flush_pending()
            current_chrom = chrom
            pending_start, pending_end = start, end
        elif pending_end is not None and start <= pending_end:
            pending_end = max(pending_end, end)
        else:
            writer.write(current_chrom, pending_start, pending_end)
            pending_start, pending_end = start, end

    flush_pending()
    writer.close()
    return writer.interval_count, writer.file_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge sorted interval files via streaming k-way merge "
            "(skip HLA lines, union overlapping and touching intervals)."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input interval files (.bed, .bed.gz, etc.), each sorted by (chromosome, start)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("merged_intervals"),
        help="Output directory for per-chromosome files (default: merged_intervals)",
    )
    args = parser.parse_args()

    for path in args.inputs:
        if not path.is_file():
            parser.error(f"not a file: {path}")

    for path in args.inputs:
        validate_sorted(path)

    interval_count, file_count = stream_merge(args.inputs, args.output_dir)
    print(
        f"Wrote {interval_count} intervals across {file_count} files in {args.output_dir}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
