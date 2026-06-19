#!/usr/bin/env python3
"""
finetune/instructions_to_sql.py
===============================
Merakit TRAIN INSTRUCTION (contoh chat system/user/assistant) dari hasil ekstraksi
+ label BEQA, lalu menulis SQL untuk tabel `train_instructions` agar masuk DB.

Memakai ulang perakit prompt dari build_lora_data.py (SYSTEM_PROMPT, build_user_prompt)
sehingga isi instruksi IDENTIK dengan data latih MLX (finetune/data/*.jsonl). Tiap
contoh ditautkan ke case_id dan mengikuti split (train/test) dari dataset_split.json.

Hanya kasus berlabel (punya klausul_khusus) yang dibuatkan instruksi.

Jalankan dari folder proyek:
    python finetune/instructions_to_sql.py --output output --out output/insert_train_instructions.sql
Lalu impor ke DB:
    mysql -h <host> -u <user> -p <db> < output/insert_train_instructions.sql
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


def _esc(v) -> str:
    if v is None:
        return "NULL"
    s = (str(v).replace("\\", "\\\\").replace("'", "\\'")
         .replace("\n", "\\n").replace("\r", "\\r").replace("\x00", ""))
    return "'" + s + "'"


def build(output_dir: Path, out_sql: Path, to_db: bool = False) -> int:
    records = load_records(output_dir)
    split_map = {}
    mpath = output_dir / "dataset_split.json"
    if mpath.exists():
        man = json.loads(mpath.read_text(encoding="utf-8"))
        split_map = {r["case_id"]: r["split"] for r in man.get("rows", [])}

    store = conn = None
    if to_db:
        from ..db import mysql_store
        store = mysql_store
        conn = mysql_store.connect(create_db=False)
        mysql_store.init_schema(conn)               # pastikan tabel ada (idempoten)

    stmts = []
    n = 0
    for rec in records:
        label = rec.get("label", {}) or {}
        klausul = (label.get("klausul_khusus") or "").strip()
        if not klausul:
            continue                      # hanya kasus berlabel
        cid = rec["case_id"]
        split = split_map.get(cid)
        user = build_user_prompt(rec)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": klausul},
        ]
        if conn is not None:
            store.save_train_instruction(conn, cid, split, SYSTEM_PROMPT, user,
                                         klausul, messages, source="build_lora_data")
        stmts.append(
            "INSERT INTO train_instructions "
            "(case_id, split, system_prompt, user_prompt, target_output, messages_json, source) VALUES "
            f"({_esc(cid)},{_esc(split)},{_esc(SYSTEM_PROMPT)},{_esc(user)},{_esc(klausul)},"
            f"{_esc(json.dumps(messages, ensure_ascii=False))},{_esc('build_lora_data')}) "
            "ON DUPLICATE KEY UPDATE split=VALUES(split), system_prompt=VALUES(system_prompt), "
            "user_prompt=VALUES(user_prompt), target_output=VALUES(target_output), "
            "messages_json=VALUES(messages_json), source=VALUES(source);"
        )
        n += 1

    header = [
        "-- insert_train_instructions.sql (auto-generated)",
        f"-- {n} train instruction (kasus berlabel). Hanya tabel train_instructions.",
        "-- Impor: mysql -h <host> -u <user> -p <db> < output/insert_train_instructions.sql",
        "SET NAMES utf8mb4;", "START TRANSACTION;", "",
    ]
    if conn is not None:
        conn.close()
    out_sql.parent.mkdir(parents=True, exist_ok=True)
    out_sql.write_text("\n".join(header + stmts + ["", "COMMIT;", ""]), encoding="utf-8")
    print(f"train_instructions: {n} contoh -> {out_sql}"
          + (" + tersimpan ke MySQL." if to_db else ""))
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Rakit train instruction -> tabel train_instructions / SQL.")
    ap.add_argument("--output", default="output")
    ap.add_argument("--out", default="output/insert_train_instructions.sql")
    ap.add_argument("--to-db", action="store_true",
                    help="Simpan train instruction langsung ke MySQL (tabel train_instructions).")
    args = ap.parse_args()
    build(Path(args.output).expanduser().resolve(), Path(args.out).expanduser().resolve(),
          to_db=args.to_db)


if __name__ == "__main__":
    main()
