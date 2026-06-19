#!/usr/bin/env python3
"""
clauses/run_selection.py
========================
Menjalankan Clause Selection Engine atas seluruh kasus di output/cases dan
menuliskan hasilnya kembali ke tiap record (blok "clause_selection"), siap
dimuat ke tabel clause_selection di database.

Sumber kelas risiko: label BEQA bila ada; jika tidak, hasil classifier (bila
sudah tersedia). Kasus tanpa risiko sama sekali memakai default 'medium'.

Jalankan dari folder proyek:
    python clauses/run_selection.py --output output
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".clauses"

from .selection_engine import ClauseSelectionEngine


def run(output_dir: Path, to_db: bool = False) -> int:
    engine = ClauseSelectionEngine()
    cases_dir = output_dir / "cases"
    files = sorted(cases_dir.glob("*.json"))

    store = conn = None
    if to_db:
        from ..db import mysql_store
        store = mysql_store
        conn = mysql_store.connect(create_db=False)
        mysql_store.init_schema(conn)               # pastikan tabel ada (idempoten)

    n = 0
    try:
        for f in files:
            rec = json.loads(f.read_text(encoding="utf-8"))
            sel = engine.select_from_record(rec)
            rec["clause_selection"] = sel.to_dict()
            f.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            if conn is not None:
                store.save_clause_selection(conn, rec["case_id"], rec["clause_selection"])
            n += 1
    finally:
        if conn is not None:
            conn.close()
    print(f"Clause selection diterapkan ke {n} kasus -> output/cases/*.json"
          + (" + tersimpan ke MySQL (clause_selection)." if to_db else " (blok 'clause_selection')."))
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Jalankan mesin pemilihan klausul (rule-based).")
    ap.add_argument("--output", default="output", help="Folder output ekstraksi.")
    ap.add_argument("--to-db", action="store_true",
                    help="Simpan hasil clause selection langsung ke MySQL (butuh pymysql + db.env).")
    args = ap.parse_args()
    run(Path(args.output).expanduser().resolve(), to_db=args.to_db)


if __name__ == "__main__":
    main()
