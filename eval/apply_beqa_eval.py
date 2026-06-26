#!/usr/bin/env python3
"""
eval/apply_beqa_eval.py
=======================
Mengimpor hasil isian LEMBAR EVALUASI BEQA (sheet 'Form Penilaian') ke basis data:
  - tabel evaluation_log (skor 5 kriteria + skor total + catatan per penilai),
  - memperbarui generated_clauses.skor_pakar (ringkasan skor pakar).

Skor total dihitung otomatis (rata-rata 5 kriteria) bila sel total kosong.

Jalankan:
    python eval/apply_beqa_eval.py --xlsx output/Form_Evaluasi_BEQA.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".eval"


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Impor hasil evaluasi BEQA ke evaluation_log.")
    ap.add_argument("--xlsx", required=True, help="Lembar evaluasi BEQA terisi.")
    args = ap.parse_args()

    from openpyxl import load_workbook
    wb = load_workbook(Path(args.xlsx).expanduser().resolve(), data_only=True)
    f = wb["Form Penilaian"]

    from ..db import mysql_store
    conn = mysql_store.connect(create_db=False)
    mysql_store.init_schema(conn)

    n = 0
    try:
        for r in range(2, f.max_row + 1):
            cid = f.cell(row=r, column=2).value
            if not cid or str(cid).strip().lower().startswith("kolom"):
                continue
            scores = [_num(f.cell(row=r, column=c).value) for c in range(5, 10)]  # E..I
            if all(s is None for s in scores):
                continue  # baris belum dinilai
            total = _num(f.cell(row=r, column=10).value)
            valid = [s for s in scores if s is not None]
            if total is None and valid:
                total = round(sum(valid) / len(valid), 2)
            row = {
                "case_id": str(cid).strip(),
                "evaluator": (f.cell(row=r, column=12).value or "BEQA"),
                "relevansi": scores[0], "spesifikasi": scores[1], "konsistensi": scores[2],
                "kepatuhan": scores[3], "kelayakan": scores[4],
                "skor_total": total, "catatan": f.cell(row=r, column=11).value,
            }
            mysql_store.save_evaluation(conn, row)
            n += 1
            print(f"  OK {row['case_id']}: total={total} (penilai={row['evaluator']})")
    finally:
        conn.close()
    print(f"\nSelesai: {n} penilaian disimpan ke evaluation_log.")


if __name__ == "__main__":
    main()
