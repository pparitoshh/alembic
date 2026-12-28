import gzip
import json
import os
import shutil
import threading
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path

# what reading a file cut off by a kill can raise (JSONDecodeError and UnicodeDecodeError are ValueErrors)
_DAMAGED = (EOFError, ValueError, gzip.BadGzipFile, zlib.error)


def _open(path: str | Path, mode: str):
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)


def _rows(path: str | Path) -> Iterator[dict]:
    with _open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[dict]:
    return list(_rows(path))


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    """Write all rows, or leave the file as it was: a kill halfway through a rewrite must not lose finished rows."""
    path = Path(path).resolve()  # through a symlink (seed_<n>/verified.jsonl), not over it
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}-{path.name}")  # keeps the .gz ending
    try:
        with _open(tmp, "wb") as f:
            for row in rows:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class JsonlAppender:
    """Thread-safe append-and-flush writer, so a killed job (wall time, preemption) keeps its finished rows.

    A `.gz` path appends gzip members, which `read_jsonl` reads back as one stream.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def repair(self) -> None:
        """Make the file safe to append to. A line cut off by a kill is dropped, or the next append would glue onto
        it; every other readable row stays, and the damaged file is kept as damaged-<name>."""
        if not self.path.exists():
            return
        try:
            for _ in _rows(self.path):
                pass
        except _DAMAGED:
            damaged = self.path.with_name("damaged-" + self.path.name)  # keeps the .gz ending
            shutil.copy2(self.path, damaged)
            write_jsonl(self.path, _readable_rows(damaged))
            print(f"[io] {self.path} had lines cut off by a kill: kept every readable row (the old file is {damaged.name})")
            return
        if self.path.suffix != ".gz" and self.path.stat().st_size:
            with open(self.path, "rb+") as f:  # a complete last row without its newline
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")

    def existing(self) -> list[dict]:
        self.repair()
        return read_jsonl(self.path) if self.path.exists() else []

    def append(self, row: dict) -> None:
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
        with self._lock, _open(self.path, "ab") as f:
            f.write(line)


def _readable_rows(path: Path) -> Iterator[dict]:
    with open(path, "rb") as f:
        for line in _gzip_lines(f) if path.suffix == ".gz" else f:
            try:
                if line.strip():
                    yield json.loads(line)
            except ValueError:
                continue


def _gzip_lines(f) -> Iterator[bytes]:
    """The lines of a gzip file up to the damage. GzipFile reads ahead and gives nothing of a block that ends in an
    error, so the finished rows just before a cut-off one would be lost."""
    member, raw, line = zlib.decompressobj(wbits=31), f.read(1 << 20), b""
    while raw:
        try:
            line += member.decompress(raw)
        except zlib.error:
            break
        *full, line = line.split(b"\n")
        yield from full
        raw = member.unused_data if member.eof else b""
        if member.eof:
            member = zlib.decompressobj(wbits=31)
        raw = raw or f.read(1 << 20)
    yield line
