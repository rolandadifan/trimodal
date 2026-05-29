"""
utils/io.py
===========
Fungsi IO generik: menemukan folder kasus, membaca/menulis JSON & JSONL.
Tidak ada logika modalitas di sini.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from .. import config
from .logging_conf import get_logger

log = get_logger(__name__)


@dataclasses.dataclass
class CasePaths:
    """Lokasi seluruh aset satu kasus underwriting."""
    case_id: str
    name: str
    root: Path
    dokumen_dir: Path
    foto_dir: Path
    meta_path: Path

    @property
    def has_meta(self) -> bool:
        return self.meta_path.exists()


def slugify(name: str) -> str:
    import re
    s = name.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[\s_-]+", "_", s)
    return s.strip("_")


def discover_cases(dataset_dir: Path) -> list[CasePaths]:
    """Temukan setiap subfolder kasus di dalam dataset_dir.

    Folder yang bukan kasus (mis. tidak punya dokumen/ maupun foto/) tetap
    dikembalikan agar bisa dilaporkan sebagai tidak lengkap oleh pipeline.
    """
    cases: list[CasePaths] = []
    if not dataset_dir.is_dir():
        log.error("Folder dataset tidak ditemukan: %s", dataset_dir)
        return cases

    for entry in sorted(dataset_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        cases.append(
            CasePaths(
                case_id=slugify(entry.name),
                name=entry.name,
                root=entry,
                dokumen_dir=entry / config.DOKUMEN_SUBDIR,
                foto_dir=entry / config.FOTO_SUBDIR,
                meta_path=entry / config.META_FILENAME,
            )
        )
    log.info("Ditemukan %d folder kasus di %s", len(cases), dataset_dir)
    return cases


def list_files(directory: Path, exts: set[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )


# --------------------------------------------------------------------------- #
# JSON helpers (sadar dataclass)
# --------------------------------------------------------------------------- #
def _default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Tidak bisa serialisasi tipe {type(obj)}")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_default),
                    encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_default) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
