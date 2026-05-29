#!/usr/bin/env python3
"""
finetune/prepare_labels.py
==========================
Menyiapkan LABEL ground-truth tiap kasus untuk fine-tuning LoRA.

LoRA melatih LLM agar menyusun klausul khusus -> jadi TARGET latihnya adalah
teks klausul yang disetujui BEQA. Skrip ini:

  --prefill : membuat/melengkapi meta.json di tiap folder kasus, dengan okupasi
              hasil ekstraksi otomatis sudah diisi (dari output/cases/*.json),
              sehingga Anda tinggal mengisi 'kelas_risiko' dan 'klausul_khusus'.
              TIDAK menimpa label yang sudah Anda isi.
  --check   : melaporkan berapa kasus yang labelnya sudah lengkap (siap latih).

Stdlib saja. Jalankan dari root proyek (folder yang berisi dataset/ dan output/):

    python finetune/prepare_labels.py --prefill
    python finetune/prepare_labels.py --check
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def slugify(name: str) -> str:
    s = re.sub(r"[^\w\s-]", "", name.strip().lower())
    return re.sub(r"[\s_-]+", "_", s).strip("_")


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def meta_skeleton(name: str, occ: dict | None) -> dict:
    occ = occ or {}
    return {
        "case_id": slugify(name),
        "nama_objek": name,
        "okupasi": {
            # diisi otomatis dari hasil ekstraksi; PERIKSA & koreksi bila perlu
            "kode_okupasi": occ.get("matched_kode"),
            "keterangan": occ.get("matched_keterangan"),
            "kelas_konstruksi": occ.get("kelas_konstruksi"),
            "tarif_bawah": occ.get("tarif_bawah"),
            "tarif_atas": occ.get("tarif_atas"),
            "sumber_match": occ.get("query_source"),
            "diverifikasi_manual": False,   # ubah True setelah Anda cek kandidat
        },
        "label": {
            "kelas_risiko": "",             # ISI: low / medium / high
            "klausul_khusus": "",           # ISI: teks klausul final (ground truth BEQA)
            "sumber_label": "BEQA",
        },
        "catatan": "",
    }


def prefill(dataset_dir: Path, output_dir: Path) -> None:
    cases = sorted([d for d in dataset_dir.iterdir()
                    if d.is_dir() and not d.name.startswith(".")],
                   key=lambda p: p.name.lower())
    for case in cases:
        slug = slugify(case.name)
        occ = None
        rec = load_json(output_dir / "cases" / f"{slug}.json")
        if rec:
            occ = rec.get("occupancy")
        meta_path = case / "meta.json"
        existing = load_json(meta_path) if meta_path.exists() else None

        skel = meta_skeleton(case.name, occ)
        if existing:
            # Pertahankan label & verifikasi yang sudah diisi user; hanya segarkan okupasi otomatis
            lbl = existing.get("label") or {}
            if lbl.get("kelas_risiko") or lbl.get("klausul_khusus"):
                skel["label"].update({k: lbl.get(k, skel["label"][k]) for k in skel["label"]})
            ex_occ = existing.get("okupasi") or {}
            if ex_occ.get("diverifikasi_manual"):
                skel["okupasi"] = ex_occ          # jangan timpa yang sudah diverifikasi
            skel["catatan"] = existing.get("catatan", "")
        meta_path.write_text(json.dumps(skel, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  meta.json disiapkan: {case.name}")
    print(f"\nSelesai. Isi 'kelas_risiko' & 'klausul_khusus' di tiap dataset/<kasus>/meta.json.")


def check(dataset_dir: Path) -> None:
    cases = sorted([d for d in dataset_dir.iterdir()
                    if d.is_dir() and not d.name.startswith(".")],
                   key=lambda p: p.name.lower())
    total = len(cases)
    siap = 0
    print(f"{'KASUS':40s} {'kelas_risiko':14s} {'klausul?':9s} status")
    print("-" * 78)
    for case in cases:
        meta = load_json(case / "meta.json")
        lbl = (meta or {}).get("label", {}) if meta else {}
        kr = (lbl.get("kelas_risiko") or "").strip()
        kk = (lbl.get("klausul_khusus") or "").strip()
        ok = bool(kr and kk)
        siap += ok
        print(f"{case.name[:40]:40s} {kr or '-':14s} {'ya' if kk else 'tidak':9s} "
              f"{'SIAP' if ok else 'perlu diisi'}")
    print("-" * 78)
    print(f"Siap latih: {siap}/{total} kasus. "
          + ("Cukup untuk uji coba LoRA." if siap >= 8 else
             "Disarankan >= 8-10 contoh sebelum melatih (dataset sangat kecil = rawan overfit)."))


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan/cek label ground-truth untuk LoRA.")
    ap.add_argument("--dataset", default="dataset", help="Folder dataset (default: ./dataset)")
    ap.add_argument("--output", default="output", help="Folder output ekstraksi (default: ./output)")
    ap.add_argument("--prefill", action="store_true", help="Buat/lengkapi meta.json (okupasi auto).")
    ap.add_argument("--check", action="store_true", help="Laporkan kesiapan label.")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise SystemExit(f"Folder dataset tidak ditemukan: {dataset_dir}")

    if args.prefill:
        prefill(dataset_dir, output_dir)
    if args.check or not args.prefill:
        check(dataset_dir)


if __name__ == "__main__":
    main()
