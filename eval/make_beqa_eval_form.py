#!/usr/bin/env python3
"""
eval/make_beqa_eval_form.py
===========================
Membuat LEMBAR EVALUASI BEQA (Excel) untuk menilai klausul hasil model pada
data uji, berdasarkan rubrik 5 kriteria (skala 1-5). Berisi tiga sheet:
  - Petunjuk        : cara penilaian + arti skala.
  - Klausul (baca)  : profil risiko, klausul ACUAN BEQA, dan klausul HASIL MODEL.
  - Form Penilaian  : kolom skor 5 kriteria (dropdown) + skor total + catatan.

Sumber klausul HASIL MODEL:
  default  : dari basis data (tabel generated_clauses) + cosine (clause_similarity).
  --no-db  : mode lokal; klausul hasil dikosongkan (placeholder) untuk template awal.

Jalankan:
    python eval/make_beqa_eval_form.py --out output/Form_Evaluasi_BEQA.xlsx
    python eval/make_beqa_eval_form.py --no-db   # template tanpa koneksi DB
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".eval"

NAVY = "1F3864"; YELLOW = "FFF2CC"; YHEAD = "BF9000"; GREY = "F2F2F2"
CRIT = ["Relevansi terhadap risiko", "Spesifikasi klausul", "Konsistensi redaksional",
        "Kepatuhan praktik underwriting", "Kelayakan implementasi"]


def _profil(rec: dict) -> str:
    ent = (rec.get("text") or {}).get("entities", {}) or {}
    occ = rec.get("occupancy", {}) or {}
    lab = rec.get("label", {}) or {}
    nilai = ent.get("nilai_pertanggungan")
    return (f"Okupasi: {ent.get('okupasi_teks') or occ.get('matched_keterangan') or '-'} · "
            f"Kelas risiko: {lab.get('kelas_risiko') or '-'} · "
            f"Nilai: {('Rp '+format(nilai, ',')) if nilai else '-'}")


def load_tests(output_dir: Path):
    sm = {}
    mp = output_dir / "dataset_split.json"
    if mp.exists():
        sm = {r["case_id"]: r["split"]
              for r in json.loads(mp.read_text(encoding="utf-8")).get("rows", [])}
    out = []
    for p in sorted((output_dir / "cases").glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if sm.get(rec["case_id"]) != "test":
            continue
        ref = (rec.get("label", {}) or {}).get("klausul_khusus", "") or ""
        out.append((rec["case_id"], rec.get("nama_objek", rec["case_id"]), _profil(rec), ref.strip(), rec))
    return out


def build(output_dir: Path, out_xlsx: Path, use_db: bool):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    tests = load_tests(output_dir)
    if not tests:
        raise SystemExit("Tidak ada kasus uji (split=test). Jalankan split dulu.")

    gen, sim = {}, {}
    if use_db:
        from ..db import mysql_store
        conn = mysql_store.connect(create_db=False)
        try:
            gen = mysql_store.get_generated_latest(conn)
            sim = mysql_store.get_similarity_map(conn)
        finally:
            conn.close()

    thin = Side(style="thin", color="BFBFBF"); border = Border(thin, thin, thin, thin)
    F = "Arial"

    def hdr(c, fill=NAVY, color="FFFFFF"):
        c.font = Font(name=F, bold=True, color=color, size=10)
        c.fill = PatternFill("solid", fgColor=fill)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    wb = Workbook()

    # --- Petunjuk ---
    s = wb.active; s.title = "Petunjuk"; s.sheet_view.showGridLines = False
    s.column_dimensions["A"].width = 2; s.column_dimensions["B"].width = 104
    def put(r, t, **kw):
        c = s.cell(row=r, column=2, value=t)
        c.font = Font(name=F, **{k: v for k, v in kw.items() if k in ("bold", "size", "color", "italic")})
        c.alignment = Alignment(wrap_text=True, vertical="top")
    s.cell(row=1, column=2, value="LEMBAR EVALUASI KLAUSUL — TIM BEQA").font = Font(name=F, bold=True, size=15, color=NAVY)
    put(3, "Penelitian Tesis: Tri-Modal Fusion untuk Underwriting Asuransi Harta Benda.", italic=True, size=10, color="595959")
    put(5, "Tujuan", bold=True, size=12, color="2E75B6")
    put(6, "Menilai kualitas klausul khusus yang DIHASILKAN MODEL pada 10 objek data uji, "
           "dibandingkan dengan klausul acuan, menggunakan rubrik 5 kriteria.", size=10)
    put(8, "Cara mengisi", bold=True, size=12, color="2E75B6")
    for i, t in enumerate([
        "1. Baca sheet 'Klausul (baca)': profil risiko, klausul acuan, dan klausul hasil model tiap objek.",
        "2. Beri skor 1-5 pada sheet 'Form Penilaian' untuk tiap kriteria (tersedia dropdown).",
        "3. Skor Total terisi otomatis (rata-rata 5 kriteria). Isi catatan, nama penilai, dan tanggal.",
    ]):
        put(9 + i, t, size=10)
    put(13, "Arti skala", bold=True, size=12, color="2E75B6")
    put(14, "1 = sangat kurang · 2 = kurang · 3 = cukup · 4 = baik · 5 = sangat baik", size=10)
    put(16, "Lima kriteria penilaian:", bold=True, size=11)
    for i, c in enumerate(CRIT):
        put(17 + i, f"• {c}", size=10)

    # --- Klausul (baca) ---
    k = wb.create_sheet("Klausul (baca)"); k.sheet_view.showGridLines = False
    kcols = [("No", 5), ("Nama Objek", 26), ("Profil Risiko", 34),
             ("Klausul Acuan (BEQA)", 55), ("Klausul Hasil Model", 55), ("Cosine", 9)]
    for j, (h, w) in enumerate(kcols, 1):
        hdr(k.cell(row=1, column=j, value=h)); k.column_dimensions[get_column_letter(j)].width = w
    for i, (cid, nama, prof, ref, rec) in enumerate(tests):
        r = i + 2
        model_clause = gen.get(cid, "") if use_db else ""
        vals = [i + 1, nama, prof, ref or "(belum ada)",
                model_clause or "[diisi otomatis dari hasil generate / DB]",
                (round(sim[cid], 3) if (cid in sim and sim[cid] is not None) else "")]
        for j, v in enumerate(vals, 1):
            c = k.cell(row=r, column=j, value=v); c.border = border
            c.font = Font(name=F, size=9)
            c.alignment = Alignment(wrap_text=True, vertical="top",
                                    horizontal="center" if j in (1, 6) else "left")
        k.row_dimensions[r].height = 150
    k.freeze_panes = "A2"

    # --- Form Penilaian ---
    f = wb.create_sheet("Form Penilaian"); f.sheet_view.showGridLines = False
    cols = [("No", 5), ("Case ID", 26), ("Nama Objek", 24), ("Cosine", 9)] + \
           [(f"*{c}\n(1-5)", 13) for c in CRIT] + \
           [("Skor Total", 11), ("Catatan", 30), ("Penilai", 16), ("Tanggal", 13)]
    fill_cols = set(range(5, 10))  # 5 kolom kriteria
    for j, (h, w) in enumerate(cols, 1):
        hdr(f.cell(row=1, column=j, value=h), fill=(YHEAD if j in fill_cols else NAVY))
        f.column_dimensions[get_column_letter(j)].width = w
    f.row_dimensions[1].height = 40
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True)
    dv.error = "Isi skor 1 sampai 5"; f.add_data_validation(dv)
    for i, (cid, nama, prof, ref, rec) in enumerate(tests):
        r = i + 2
        cval = (round(sim[cid], 3) if (cid in sim and sim[cid] is not None) else "")
        f.cell(row=r, column=1, value=i + 1)
        f.cell(row=r, column=2, value=cid)
        f.cell(row=r, column=3, value=nama)
        f.cell(row=r, column=4, value=cval)
        # skor total = rata-rata kolom E..I (5..9)
        f.cell(row=r, column=10, value=f"=IFERROR(AVERAGE(E{r}:I{r}),\"\")")
        for j in range(1, len(cols) + 1):
            c = f.cell(row=r, column=j); c.border = border; c.font = Font(name=F, size=10)
            c.alignment = Alignment(horizontal="center" if j in {1, 4, 10} | fill_cols else "left",
                                    vertical="center", wrap_text=True)
            if j in fill_cols:
                c.fill = PatternFill("solid", fgColor=YELLOW)
        dv.add(f"E{r}:I{r}")
        f.row_dimensions[r].height = 30
    f.freeze_panes = "A2"
    f.cell(row=len(tests) + 3, column=2,
           value="Kolom kuning = skor 1-5 (wajib diisi). Skor Total otomatis = rata-rata 5 kriteria.").font = \
        Font(name=F, italic=True, size=9, color="7F6000")

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_xlsx))
    print(f"Form evaluasi BEQA: {len(tests)} objek -> {out_xlsx}"
          + ("" if use_db else "  (mode template: klausul hasil masih placeholder)"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Buat lembar evaluasi BEQA (xlsx).")
    ap.add_argument("--output", default="output")
    ap.add_argument("--out", default="output/Form_Evaluasi_BEQA.xlsx")
    ap.add_argument("--no-db", action="store_true", help="Mode lokal tanpa DB (template awal).")
    args = ap.parse_args()
    build(Path(args.output).expanduser().resolve(),
          Path(args.out).expanduser().resolve(), use_db=not args.no_db)


if __name__ == "__main__":
    main()
