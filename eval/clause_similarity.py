#!/usr/bin/env python3
"""
eval/clause_similarity.py
=========================
EVALUASI KECOCOKAN KLAUSUL — Cosine Similarity pada DATA UJI (held-out).

Tujuan: mengukur kedekatan semantik antara klausul yang DIHASILKAN model dengan
klausul ACUAN (ground-truth BEQA) pada 10 kasus data uji, sebelum validasi pakar.

Tahapan:
  1. Ambil kasus split='test' + klausul acuan (label.klausul_khusus).
  2. Ambil klausul hasil model:
       --from db       -> baca generated_clauses (hasil generate sebelumnya), atau
       --from generate -> generate saat itu juga (butuh mlx-lm + adapter).
  3. Embed acuan & hasil dengan IndoBERT (mean-pooling) -> vektor 768-d.
  4. Hitung cosine self (hasil vs acuan-sendiri) dan baseline (rata-rata hasil vs
     acuan kasus LAIN) untuk mengoreksi efek template.
  5. Tentukan status (cocok/cukup/kurang) + penanda lebih-baik-dari-baseline.
  6. Simpan ke tabel clause_similarity dan tampilkan tabel ringkas.

Ambang absolut (dapat disesuaikan): cocok >= 0.85, cukup >= 0.70, selain itu kurang.

Jalankan:
    python eval/clause_similarity.py --from db          # default, simpan ke DB
    python eval/clause_similarity.py --from generate --adapter finetune/adapters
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

import numpy as np

from .. import config
from ..finetune.build_lora_data import SYSTEM_PROMPT, build_user_prompt

TH_COCOK, TH_CUKUP = 0.85, 0.70


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def status_of(c: float) -> str:
    return "cocok" if c >= TH_COCOK else ("cukup" if c >= TH_CUKUP else "kurang")


def load_test(output_dir: Path):
    """Kembalikan list (case_id, nama, reference_clause) untuk split=test berlabel."""
    sm = {}
    mp = output_dir / "dataset_split.json"
    if mp.exists():
        sm = {r["case_id"]: r["split"]
              for r in json.loads(mp.read_text(encoding="utf-8")).get("rows", [])}
    out = []
    for p in sorted((output_dir / "cases").glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        cid = rec["case_id"]
        if sm.get(cid) != "test":
            continue
        ref = (rec.get("label", {}) or {}).get("klausul_khusus", "") or ""
        if ref.strip():
            out.append((cid, rec.get("nama_objek", cid), ref.strip(), rec))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluasi cosine similarity klausul (data uji).")
    ap.add_argument("--output", default="output")
    ap.add_argument("--from", dest="src", default="db", choices=["db", "generate"],
                    help="Sumber klausul hasil: db (generated_clauses) atau generate (mlx).")
    ap.add_argument("--model", default="finetune/base-qwen-4bit")
    ap.add_argument("--adapter", default="finetune/adapters")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-db", action="store_true", help="Jangan simpan ke database.")
    args = ap.parse_args()

    out_dir = Path(args.output).expanduser().resolve()
    tests = load_test(out_dir)
    if not tests:
        raise SystemExit("Tidak ada kasus uji berlabel. Pastikan split=test memiliki klausul acuan.")
    print(f"Kasus uji berlabel: {len(tests)}")

    # koneksi DB (untuk baca generated dan/atau simpan hasil)
    store = conn = None
    need_db = (args.src == "db") or (not args.no_db)
    if need_db:
        from ..db import mysql_store
        store = mysql_store
        conn = mysql_store.connect(create_db=False)
        mysql_store.init_schema(conn)

    # ---- klausul hasil model ----
    generated = {}
    if args.src == "db":
        generated = store.get_generated_latest(conn)
        missing = [c for c, *_ in tests if c not in generated]
        if missing:
            print(f"PERINGATAN: {len(missing)} kasus belum ada di generated_clauses: {missing}")
            print("  Jalankan generate dulu (--to-db), atau pakai --from generate.")
    else:  # generate sekarang
        from mlx_lm import load, generate
        model, tok = load(args.model, adapter_path=args.adapter)
        for cid, nama, ref, rec in tests:
            user = build_user_prompt(rec)
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                add_generation_prompt=True, tokenize=False)
            generated[cid] = generate(model, tok, prompt=prompt, max_tokens=args.max_tokens, verbose=False)

    pairs = [(cid, nama, ref, generated.get(cid, "")) for cid, nama, ref, _ in tests
             if generated.get(cid, "").strip()]
    if not pairs:
        raise SystemExit("Tidak ada pasangan (acuan, hasil) yang lengkap untuk dievaluasi.")

    # ---- embedding IndoBERT (mean-pooling) ----
    from ..extractors.text_embedding import TextEmbedder
    ecfg = config.TextEmbeddingConfig(); ecfg.pooling = "mean"; ecfg.compute_text_embedding = True
    emb = TextEmbedder(ecfg)
    if not emb._ensure_model():
        raise SystemExit("Butuh torch + transformers untuk embedding IndoBERT.")

    def vec(text):
        r = emb.embed_text(text)
        return r.vector if r.ok else np.zeros(ecfg.embedding_dim, dtype=np.float32)

    ref_vecs = [vec(ref) for _, _, ref, _ in pairs]
    gen_vecs = [vec(gen) for _, _, _, gen in pairs]

    # ---- cosine self + baseline (tak-cocok) ----
    print("\n=== HASIL EVALUASI KECOCOKAN KLAUSUL (cosine similarity) ===")
    print(f"{'kasus':32s} {'self':>6} {'base':>6} {'margin':>7} status")
    selfs = []
    for i, (cid, nama, ref, gen) in enumerate(pairs):
        self_c = cosine(gen_vecs[i], ref_vecs[i])
        others = [cosine(gen_vecs[i], ref_vecs[j]) for j in range(len(pairs)) if j != i]
        base_c = float(np.mean(others)) if others else 0.0
        margin = self_c - base_c
        st = status_of(self_c)
        better = self_c > base_c
        selfs.append(self_c)
        print(f"{cid[:32]:32s} {self_c:6.3f} {base_c:6.3f} {margin:+7.3f} {st}"
              + (" ↑" if better else " ↓"))
        if conn is not None and not args.no_db:
            store.save_clause_similarity(conn, {
                "case_id": cid, "split": "test", "self_cosine": round(self_c, 4),
                "baseline_cosine": round(base_c, 4), "margin": round(margin, 4),
                "status": st, "better_than_baseline": better,
                "embed_model": ecfg.model_name, "pooling": "mean",
                "ref_len": len(ref), "gen_len": len(gen)})

    if conn is not None:
        conn.close()
    n = len(selfs)
    print(f"\nRata-rata self-cosine : {np.mean(selfs):.3f}")
    print(f"Kasus 'cocok' (>= {TH_COCOK}) : {sum(1 for c in selfs if c>=TH_COCOK)}/{n}")
    print("Catatan: cosine bersifat indikatif; keputusan akhir tetap pada validasi pakar BEQA.")
    if not args.no_db:
        print("Hasil tersimpan di tabel clause_similarity.")


if __name__ == "__main__":
    main()
