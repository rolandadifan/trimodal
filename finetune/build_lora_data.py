#!/usr/bin/env python3
"""
finetune/build_lora_data.py
===========================
Mengubah hasil ekstraksi (output/cases/*.json) + label ground-truth menjadi
dataset latih LoRA berformat CHAT MLX-LM (train/valid/test.jsonl).

Sesuai arahan tesis: LLM (via LoRA) dilatih menyusun KLAUSUL KHUSUS formal/legal
berdasarkan PROFIL RISIKO tri-modal (okupasi+tarif dari okupasi.pdf, entitas teks,
ringkasan visual, dan kelas risiko low/medium/high). Maka tiap contoh:

    system    : peran asisten underwriting
    user      : profil risiko kasus (gabungan 3 modalitas)
    assistant : teks klausul khusus (TARGET = label BEQA)

Hanya kasus yang labelnya sudah diisi yang dipakai. Split 80/20 (train/valid)
sesuai tesis; bila cukup, sisakan test kecil.

Stdlib saja. Jalankan dari root proyek:

    python finetune/build_lora_data.py --output output --out finetune/data
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "Anda adalah asisten underwriting Asuransi Harta Benda pada pialang asuransi. "
    "Berdasarkan profil risiko yang diberikan, susun draf KLAUSUL KHUSUS "
    "(perluasan atau pengecualian) dalam bahasa Indonesia yang formal, legal, dan "
    "konsisten dengan terminologi teknis asuransi."
)


def load_records(output_dir: Path) -> list[dict]:
    cases_dir = output_dir / "cases"
    recs: list[dict] = []
    if cases_dir.is_dir():
        for p in sorted(cases_dir.glob("*.json")):
            try:
                recs.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    else:  # fallback: dataset.jsonl
        ds = output_dir / "dataset.jsonl"
        if ds.exists():
            for line in ds.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    recs.append(json.loads(line))
    return recs


def build_user_prompt(rec: dict) -> str:
    ent = (rec.get("text") or {}).get("entities", {}) or {}
    occ = rec.get("occupancy", {}) or {}
    vis = rec.get("visual", {}) or {}
    label = rec.get("label", {}) or {}
    catatan = ent.get("catatan_surveyor") or []
    lines = [
        f"Objek pertanggungan: {rec.get('nama_objek')}",
        f"Okupasi (SEOJK 6/2017): {occ.get('matched_kode')} - {occ.get('matched_keterangan')}",
        f"Kelas konstruksi: {occ.get('kelas_konstruksi')}",
        f"Tarif premi acuan (per-mil): {occ.get('tarif_bawah')} - {occ.get('tarif_atas')}",
        f"Okupasi (teks dokumen): {ent.get('okupasi_teks')}",
        f"Nilai pertanggungan: {ent.get('nilai_pertanggungan')}",
        f"Kelas risiko: {label.get('kelas_risiko')}",
        f"Jumlah foto inspeksi: {vis.get('n_images')}",
    ]
    if catatan:
        lines.append("Catatan surveyor: " + " | ".join(str(c) for c in catatan[:5]))
    lines.append("\nSusun draf klausul khusus yang sesuai.")
    return "\n".join(lines)


def to_chat_example(rec: dict, demo: bool = False) -> dict | None:
    label = rec.get("label", {}) or {}
    klausul = (label.get("klausul_khusus") or "").strip()
    if not klausul:
        if not demo:
            return None
        # MODE DEMO: placeholder bertanda jelas, HANYA untuk menguji toolchain.
        occ = rec.get("occupancy", {}) or {}
        klausul = (
            "[CONTOH-UJI — BUKAN KLAUSUL ASLI] Dengan ini diatur ketentuan khusus "
            f"atas objek {rec.get('nama_objek')} dengan okupasi "
            f"{occ.get('matched_kode')} ({occ.get('matched_keterangan')}), "
            "sepanjang sesuai syarat dan ketentuan Polis Property All Risk yang berlaku."
        )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(rec)},
            {"role": "assistant", "content": klausul},
        ]
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bangun data latih LoRA (format chat MLX).")
    ap.add_argument("--output", default="output", help="Folder output ekstraksi (default: ./output)")
    ap.add_argument("--out", default="finetune/data", help="Folder tujuan train/valid/test.jsonl")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="Porsi validasi DARI train (default 0.2)")
    ap.add_argument("--split", nargs="?", const="__default__",
                    help="Pakai manifest split kanonik (default output/dataset_split.json) agar "
                         "test = data evaluasi yang sama dengan DB. Tanpa flag ini, fallback ke "
                         "split acak lama.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--demo", action="store_true",
                    help="UJI TOOLCHAIN: isi klausul placeholder bertanda untuk kasus tanpa label "
                         "(model hasilnya TIDAK berguna; hanya untuk memastikan MLX jalan).")
    args = ap.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    records = load_records(output_dir)
    n_label = sum(1 for r in records if ((r.get("label") or {}).get("klausul_khusus") or "").strip())

    # ---- Tentukan split: manifest kanonik (disarankan) atau fallback acak ----
    split_map: dict[str, str] = {}
    if args.split:
        mpath = (output_dir / "dataset_split.json" if args.split == "__default__"
                 else Path(args.split).expanduser().resolve())
        if not mpath.exists():
            raise SystemExit(f"Manifest split tidak ditemukan: {mpath}. "
                             "Jalankan dulu: python finetune/make_split.py")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        split_map = {r["case_id"]: r["split"] for r in manifest.get("rows", [])}
        print(f"Memakai manifest split: {mpath.name} "
              f"(train={sum(v=='train' for v in split_map.values())}, "
              f"test={sum(v=='test' for v in split_map.values())})")

    def mk(rec):
        return to_chat_example(rec, demo=args.demo)

    if split_map:
        # Pisahkan PERSIS sesuai peruntukan train/test di DB; valid diambil dari train.
        train_recs = [r for r in records if split_map.get(r["case_id"]) == "train"]
        test_recs = [r for r in records if split_map.get(r["case_id"]) == "test"]
        train_ex = [ex for r in train_recs if (ex := mk(r))]
        test = [ex for r in test_recs if (ex := mk(r))]
        print(f"Record: {len(records)} | berlabel asli: {n_label} | "
              f"train berlabel: {len(train_ex)} | test berlabel: {len(test)}"
              + ("  (MODE DEMO)" if args.demo else ""))
        random.seed(args.seed)
        random.shuffle(train_ex)
        n_val = max(1, round(len(train_ex) * args.val_ratio)) if len(train_ex) >= 5 else max(1, len(train_ex) // 5)
        valid = train_ex[:n_val]
        train = train_ex[n_val:]
    else:
        # ---- Fallback lama: split acak bila tanpa manifest ----
        examples = [ex for r in records if (ex := mk(r))]
        print(f"Record terbaca: {len(records)} | berlabel asli: {n_label} | dipakai: {len(examples)}"
              + ("  (MODE DEMO: placeholder)" if args.demo else ""))
        if not args.demo and len(examples) < 4:
            print("\nContoh berlabel terlalu sedikit (<4). Isi dulu 'klausul_khusus' di meta.json "
                  "(lihat finetune/prepare_labels.py), jalankan ulang ekstraksi, lalu ulangi.")
            if not examples:
                return
        random.seed(args.seed)
        random.shuffle(examples)
        n = len(examples)
        n_val = max(1, round(n * args.val_ratio)) if n >= 5 else max(1, n // 5)
        valid = examples[:n_val]
        train = examples[n_val:]
        test = []
        if n >= 15:
            n_test = max(1, round(n * 0.1))
            test = train[-n_test:]
            train = train[:-n_test]

    if args.demo:
        print("PERINGATAN: --demo memakai klausul placeholder. HANYA untuk menguji rantai MLX; "
              "ganti dengan label asli sebelum hasil dipakai.")
    n = len(train) + len(valid) + len(test)

    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "valid.jsonl", valid)
    if test:
        write_jsonl(out_dir / "test.jsonl", test)

    print(f"Ditulis ke {out_dir}:")
    print(f"  train.jsonl: {len(train)}")
    print(f"  valid.jsonl: {len(valid)}")
    if test:
        print(f"  test.jsonl : {len(test)}")
    if n < 10:
        print("\nCatatan: dataset sangat kecil -> rawan overfitting. Pakai iters rendah "
              "(200-300), rank kecil (8), dan pantau val loss. Pertimbangkan augmentasi "
              "(parafrase profil) bila perlu.")


if __name__ == "__main__":
    main()