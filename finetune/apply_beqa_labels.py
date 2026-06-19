#!/usr/bin/env python3
"""
finetune/apply_beqa_labels.py
=============================
Menulis LABEL hasil isian tim BEQA (dari Form_Permintaan_Label_BEQA.xlsx) ke:
  - dataset/<kasus>/meta.json   (label klausul + kelas risiko + okupasi terverifikasi)
  - output/cases/<case_id>.json (label + occupancy + status/missing diperbarui)

Sehingga has_label menjadi terisi dan kasus siap dimuat ke database / dipakai
pada evaluasi (atau fine-tuning untuk kasus train).

Pemetaan baris form -> kasus memakai slugify(nama_objek). Kode okupasi yang
dikonfirmasi BEQA dicari keterangan & tarifnya dari okupasi.pdf.

Jalankan dari folder proyek:
    python finetune/apply_beqa_labels.py --xlsx Form_Permintaan_Label_BEQA.xlsx
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Bootstrap agar relative import paket bekerja saat dijalankan sebagai skrip.
if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".finetune"

from ..extractors.okupasi_reference import OccupancyReference

VALID_RISK = {"low", "medium", "high"}


def slugify(s: str) -> str:
    s = re.sub(r"[^\w\s-]", "", s.strip().lower())
    return re.sub(r"[\s_-]+", "_", s).strip("_")


def _folder_for(cid: str, dataset_dir: Path) -> Path | None:
    for d in dataset_dir.iterdir():
        if d.is_dir() and slugify(d.name) == cid:
            return d
    return None


def read_form(xlsx_path: Path) -> list[dict]:
    from openpyxl import load_workbook
    wb = load_workbook(xlsx_path, data_only=True)
    f = wb["Form Klausul BEQA"]
    rows = []
    for r in range(3, f.max_row + 1):
        nama = f.cell(row=r, column=2).value
        if not nama or str(nama).strip().startswith("Keterangan"):
            continue
        rows.append({
            "nama": str(nama).strip(),
            "klausul": (f.cell(row=r, column=7).value or ""),
            "risiko": str(f.cell(row=r, column=8).value or "").strip().lower(),
            "kode": (str(f.cell(row=r, column=9).value).strip()
                     if f.cell(row=r, column=9).value is not None else None),
            "alasan": (f.cell(row=r, column=10).value or ""),
            "diisi_oleh": (f.cell(row=r, column=11).value or ""),
        })
    return rows


def apply_labels(xlsx: Path, dataset_dir: Path, output_dir: Path, okupasi_pdf: Path):
    ref = OccupancyReference.from_pdf(okupasi_pdf)
    rows = read_form(xlsx)
    ok, skipped = 0, []

    for row in rows:
        cid = slugify(row["nama"])
        klausul = str(row["klausul"]).strip()
        risiko = row["risiko"]
        if not klausul or risiko not in VALID_RISK:
            skipped.append((row["nama"], "klausul/risiko kosong/invalid"))
            continue

        case_json = output_dir / "cases" / f"{cid}.json"
        if not case_json.exists():
            skipped.append((row["nama"], f"output/cases/{cid}.json tidak ada"))
            continue
        rec = json.loads(case_json.read_text(encoding="utf-8"))

        # kelas konstruksi untuk lookup tarif okupasi
        occ = rec.get("occupancy", {}) or {}
        kelas = occ.get("kelas_konstruksi") or 2
        kode = row["kode"]
        ket, tb, ta = None, None, None
        if kode:
            code = ref.get(kode)
            if code:
                ket = code.keterangan
                tarif = code.tarif_kelas(kelas) or code.tarif_kelas(1)
                if tarif:
                    tb, ta = tarif

        # --- update output/cases record ---
        rec["label"] = {"kelas_risiko": risiko, "klausul_khusus": klausul,
                        "sumber_label": "BEQA"}
        if kode and ket:
            occ.update({"matched": True, "matched_kode": kode, "matched_keterangan": ket,
                        "query_source": "label_beqa", "tarif_bawah": tb, "tarif_atas": ta})
            rec["occupancy"] = occ
        # recompute status/missing
        miss = []
        if (rec.get("visual", {}) or {}).get("n_images", 0) < 3:
            miss.append("foto<3")
        if (rec.get("text", {}) or {}).get("n_documents", 0) == 0:
            miss.append("tanpa_dokumen")
        if not (rec.get("occupancy", {}) or {}).get("matched"):
            miss.append("okupasi_tak_match")
        rec["missing"] = miss
        rec["status"] = "complete" if not miss else "partial"
        case_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

        # --- update meta.json ---
        folder = _folder_for(cid, dataset_dir)
        if folder:
            mpath = folder / "meta.json"
            meta = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {
                "case_id": cid, "nama_objek": row["nama"], "okupasi": {}, "label": {}, "catatan": ""}
            meta.setdefault("okupasi", {})
            if kode and ket:
                meta["okupasi"].update({
                    "kode_okupasi": kode, "keterangan": ket, "kelas_konstruksi": kelas,
                    "tarif_bawah": tb, "tarif_atas": ta, "sumber_match": "BEQA",
                    "diverifikasi_manual": True})
            meta["label"] = {"kelas_risiko": risiko, "klausul_khusus": klausul,
                             "sumber_label": "BEQA"}
            if row["alasan"]:
                meta["catatan"] = str(row["alasan"]).strip()
            mpath.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        ok += 1
        print(f"  OK {cid}: risiko={risiko}, klausul={len(klausul)} char, okupasi={kode or '-'}")

    print(f"\nSelesai: {ok} label diterapkan; {len(skipped)} dilewati.")
    for n, why in skipped:
        print(f"  - dilewati: {n} ({why})")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Terapkan label BEQA dari Excel ke meta.json + output/cases.")
    ap.add_argument("--xlsx", required=True, help="Path Form_Permintaan_Label_BEQA.xlsx terisi.")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--output", default="output")
    ap.add_argument("--okupasi", default="dataset/okupasi.pdf")
    args = ap.parse_args()
    apply_labels(Path(args.xlsx).expanduser().resolve(),
                 Path(args.dataset).expanduser().resolve(),
                 Path(args.output).expanduser().resolve(),
                 Path(args.okupasi).expanduser().resolve())


if __name__ == "__main__":
    main()
