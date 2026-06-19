#!/usr/bin/env python3
"""
db/export_sql.py
================
Menghasilkan FILE SQL siap-impor (INSERT) dari hasil ekstraksi, tanpa perlu
koneksi langsung ke server MySQL. Berguna bila database berjalan di komputer
lokal yang tidak bisa dijangkau dari lingkungan eksekusi.

Output identik dengan yang ditulis db/mysql_store.py (live insert), karena modul
ini MEMAKAI ULANG fungsi save_record / load_okupasi_reference / load_split lewat
"cursor palsu" yang merender SQL berparameter menjadi SQL literal yang ter-escape.

Urutan: referensi okupasi -> seluruh kasus (cases + tabel anak) -> dataset_split.
Dibungkus FOREIGN_KEY_CHECKS=0 + transaksi agar aman diimpor sekali jalan.

Jalankan dari root proyek:
    python -m db.export_sql --okupasi dataset/okupasi.pdf --split --out output/insert_dataset.sql

Impor di MySQL Anda:
    mysql -u <user> -p <nama_db> < output/insert_dataset.sql
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Bootstrap agar bisa dijalankan sebagai modul maupun skrip lepas.
if __name__ == "__main__" and __package__ in (None, ""):
    import sys
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".db"

from . import mysql_store as store

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Escaping & "cursor" perender SQL
# --------------------------------------------------------------------------- #
def _esc(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    s = (s.replace("\\", "\\\\").replace("'", "\\'")
          .replace("\n", "\\n").replace("\r", "\\r").replace("\x00", ""))
    return "'" + s + "'"


def _render(query: str, params) -> str:
    """Ganti tiap placeholder %s pada QUERY dengan nilai ter-escape."""
    if params is None:
        return query.strip()
    parts = query.split("%s")
    if len(parts) - 1 != len(params):
        raise ValueError(f"Jumlah placeholder != params: {query[:60]}")
    rendered = parts[0]
    for seg, val in zip(parts[1:], params):
        rendered += _esc(val) + seg
    return " ".join(rendered.split()).strip()


class DumpCursor:
    def __init__(self, sink: list[str]):
        self.sink = sink

    def execute(self, query: str, params=None):
        self.sink.append(_render(query, params) + ";")

    def executemany(self, query: str, seq):
        for row in (seq or []):
            self.sink.append(_render(query, row) + ";")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DumpConn:
    """Koneksi palsu: alih-alih mengeksekusi, mengumpulkan SQL literal."""
    def __init__(self):
        self.sink: list[str] = []

    def cursor(self):
        return DumpCursor(self.sink)

    def commit(self):
        pass


# --------------------------------------------------------------------------- #
# Orkestrasi export
# --------------------------------------------------------------------------- #
def export(output_dir: Path, okupasi_pdf: Path | None,
           split_manifest: Path | None, out_path: Path) -> Path:
    conn = DumpConn()
    header = [
        "-- =====================================================================",
        "-- insert_dataset.sql  --  data dataset Tri-Modal Fusion (auto-generated)",
        "-- Impor: mysql -u <user> -p <nama_db> < insert_dataset.sql",
        "-- Skema harus sudah dibuat lebih dulu (db/schema.sql).",
        "-- =====================================================================",
        "SET NAMES utf8mb4;",
        "SET FOREIGN_KEY_CHECKS = 0;",
        "START TRANSACTION;",
        "",
    ]

    sections: list[str] = []

    if okupasi_pdf and okupasi_pdf.exists():
        conn.sink.clear()
        store.load_okupasi_reference(conn, okupasi_pdf)
        sections.append("-- ----- Referensi okupasi (okupasi.pdf / SEOJK 6/2017) -----")
        sections += conn.sink[:]
        sections.append("")

    # Kasus (cases + seluruh tabel anak)
    cases_dir = output_dir / "cases"
    import json
    files = sorted(cases_dir.glob("*.json"))
    sections.append(f"-- ----- {len(files)} kasus (cases + dokumen + teks + visual + okupasi + label) -----")
    for f in files:
        conn.sink.clear()
        store.save_record(conn, json.loads(f.read_text(encoding="utf-8")))
        sections.append(f"-- kasus: {f.stem}")
        sections += conn.sink[:]
    sections.append("")

    # Split
    if split_manifest is None:
        split_manifest = output_dir / "dataset_split.json"
    if split_manifest.exists():
        conn.sink.clear()
        store.load_split(conn, split_manifest)
        sections.append("-- ----- Pembagian dataset train/test (dataset_split) -----")
        sections += conn.sink[:]
        sections.append("")

    footer = ["COMMIT;", "SET FOREIGN_KEY_CHECKS = 1;", ""]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(header + sections + footer), encoding="utf-8")
    n_stmt = sum(1 for s in sections if s and not s.startswith("--"))
    print(f"Ditulis {out_path} ({n_stmt} statement INSERT/DELETE).")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export INSERT SQL dataset Tri-Modal Fusion.")
    ap.add_argument("--output", default=str(ROOT / "output"), help="Folder output ekstraksi.")
    ap.add_argument("--okupasi", help="Path okupasi.pdf (untuk INSERT tabel referensi).")
    ap.add_argument("--split", nargs="?", const="__default__",
                    help="Sertakan dataset_split (default output/dataset_split.json).")
    ap.add_argument("--out", default=str(ROOT / "output" / "insert_dataset.sql"),
                    help="File SQL keluaran.")
    args = ap.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    okupasi = Path(args.okupasi).expanduser().resolve() if args.okupasi else None
    split = None
    if args.split and args.split != "__default__":
        split = Path(args.split).expanduser().resolve()
    elif args.split == "__default__":
        split = output_dir / "dataset_split.json"
    export(output_dir, okupasi, split, Path(args.out).expanduser().resolve())


if __name__ == "__main__":
    main()
