#!/usr/bin/env python3
"""
finetune/generate_clauses.py
============================
INFERENSI: jalankan model hasil fine-tuning (base LLM + adapter LoRA) untuk
menghasilkan DRAF KLAUSUL KHUSUS dari profil risiko tiap kasus, lalu:
  - simpan teks + prompt + parameter ke tabel generated_clauses (--to-db), dan
  - render ke dokumen Word (.docx) per kasus (sesuai output tesis).

Prompt dirakit memakai perakit yang sama dengan data latih (build_lora_data),
sehingga konsisten dengan saat training.

Butuh Apple Silicon + mlx-lm (pip install mlx-lm). Dijalankan di Mac Anda.

Contoh:
    # hasilkan klausul untuk data TEST, simpan ke DB + Word
    python finetune/generate_clauses.py --split test --to-db \\
        --model finetune/base-qwen-4bit --adapter finetune/adapters \\
        --docx-dir output/generated_docx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".finetune"

from .build_lora_data import SYSTEM_PROMPT, build_user_prompt, load_records


def _select_cases(records, split_map, which, only_case=None):
    if only_case:
        return [r for r in records if r["case_id"] == only_case]
    out = []
    for r in records:
        cid = r["case_id"]
        if which == "all" or split_map.get(cid) == which:
            out.append(r)
    return out


def _render_docx(path: Path, nama: str, user_prompt: str, klausul: str,
                 model_name: str):
    """Render klausul ke dokumen Word sederhana. Butuh python-docx."""
    try:
        from docx import Document
    except Exception:
        return None
    doc = Document()
    doc.add_heading("Draf Klausul Khusus Asuransi Harta Benda", level=0)
    doc.add_heading(nama, level=1)
    doc.add_paragraph(f"Model: {model_name}").italic = True
    doc.add_heading("Profil Risiko (input)", level=2)
    for line in user_prompt.split("\n"):
        if line.strip():
            doc.add_paragraph(line, style="List Bullet")
    doc.add_heading("Klausul Khusus (hasil model)", level=2)
    for para in klausul.split("\n"):
        doc.add_paragraph(para)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generasi klausul (LLM+LoRA) -> DB + Word.")
    ap.add_argument("--output", default="output")
    ap.add_argument("--model", default="finetune/base-qwen-4bit", help="Model dasar (path/HF id).")
    ap.add_argument("--adapter", default="finetune/adapters", help="Folder adapter LoRA.")
    ap.add_argument("--split", default="test", choices=["test", "train", "all"],
                    help="Kasus mana yang digenerate (default: test).")
    ap.add_argument("--case", default=None,
                    help="Hanya generate SATU kasus (case_id). Mengabaikan --split.")
    ap.add_argument("--show", action="store_true",
                    help="Tampilkan teks klausul lengkap di layar.")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--to-db", action="store_true", help="Simpan hasil ke tabel generated_clauses.")
    ap.add_argument("--docx-dir", default="output/generated_docx", help="Folder output .docx.")
    args = ap.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    records = load_records(output_dir)
    split_map = {}
    mpath = output_dir / "dataset_split.json"
    if mpath.exists():
        split_map = {r["case_id"]: r["split"]
                     for r in json.loads(mpath.read_text(encoding="utf-8")).get("rows", [])}
    cases = _select_cases(records, split_map, args.split, only_case=args.case)
    if args.case and not cases:
        raise SystemExit(f"case_id '{args.case}' tidak ditemukan di output/cases.")
    print(f"Akan generate {len(cases)} kasus"
          + (f" (case={args.case})." if args.case else f" (split={args.split})."))
    # tampilkan teks penuh otomatis bila hanya 1 kasus
    show = args.show or len(cases) == 1

    # mlx-lm (lazy import; hanya di Mac Apple Silicon)
    try:
        from mlx_lm import load, generate
    except Exception as exc:
        raise SystemExit("mlx-lm tidak tersedia. Jalankan di Mac: pip install mlx-lm. "
                         f"Detail: {exc}")
    model, tokenizer = load(args.model, adapter_path=args.adapter)

    store = conn = None
    if args.to_db:
        from ..db import mysql_store
        store = mysql_store
        conn = mysql_store.connect(create_db=False)
        mysql_store.init_schema(conn)

    params = {"model": args.model, "adapter": args.adapter,
              "max_tokens": args.max_tokens, "temp": args.temp}
    docx_dir = Path(args.docx_dir).expanduser().resolve()
    n = 0
    try:
        for rec in cases:
            cid = rec["case_id"]
            user = build_user_prompt(rec)
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user}]
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                   tokenize=False)
            text = generate(model, tokenizer, prompt=prompt,
                            max_tokens=args.max_tokens, verbose=False)
            dpath = _render_docx(docx_dir / f"{cid}.docx", rec.get("nama_objek", cid),
                                 user, text, args.model)
            if conn is not None:
                store.save_generated_clause(conn, cid, text, prompt, params, dpath, args.model)
            n += 1
            print(f"  [{n}/{len(cases)}] {cid}: {len(text)} char"
                  + (f" -> {dpath}" if dpath else "")
                  + (" -> DB" if conn else ""))
            if show:
                print("\n----- PROFIL RISIKO (input) -----\n" + user)
                print("\n----- KLAUSUL HASIL MODEL -----\n" + text + "\n")
    finally:
        if conn is not None:
            conn.close()
    print(f"Selesai generate {n} klausul"
          + (" (tersimpan ke generated_clauses + Word)." if args.to_db else " (Word saja)."))


if __name__ == "__main__":
    main()
