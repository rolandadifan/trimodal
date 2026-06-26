#!/usr/bin/env python3
"""
db/mysql_store.py
=================
Menyimpan hasil ekstraksi Tri-Modal Fusion (output/cases/*.json) ke MySQL sesuai
skema db/schema.sql. Modul ini TIDAK mengekstrak apa pun -- ia hanya memetakan
record per kasus ke tabel-tabel relasional dan melakukan upsert.

Koneksi diambil dari environment variable (atau argumen CLI):
    MYSQL_HOST (default 127.0.0.1)   MYSQL_PORT (default 3306)
    MYSQL_USER (default root)        MYSQL_PASSWORD (default "")
    MYSQL_DB   (default trimodal)

Dependensi: PyMySQL  ->  pip install pymysql

Pemakaian:
    # 1) buat skema (sekali)
    python -m trimodal.db.mysql_store --init
    # 2) muat referensi okupasi + seluruh kasus hasil ekstraksi
    python -m trimodal.db.mysql_store --load --output output --okupasi dataset/okupasi.pdf
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
load_dotenv()

# Bootstrap agar bisa dijalankan sebagai `python db/mysql_store.py` maupun modul.
if __name__ == "__main__" and __package__ in (None, ""):
    import sys
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".db"

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


# --------------------------------------------------------------------------- #
# Koneksi
# --------------------------------------------------------------------------- #
def _connect(create_db: bool = False):
    try:
        import pymysql
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "PyMySQL belum terpasang. Jalankan: pip install pymysql"
        ) from exc

    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "")
    db = os.getenv("MYSQL_DB", "trimodal")

    if create_db:
        tmp = pymysql.connect(host=host, port=port, user=user, password=password,
                              charset="utf8mb4")
        with tmp.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        tmp.commit()
        tmp.close()

    return pymysql.connect(host=host, port=port, user=user, password=password,
                           database=db, charset="utf8mb4", autocommit=False)


def _j(value: Any) -> str | None:
    """Serialisasi ke JSON untuk kolom JSON MySQL (None tetap None)."""
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Skema
# --------------------------------------------------------------------------- #
def _split_statements(sql: str) -> list[str]:
    """Pisah skrip SQL jadi statement individual.

    Buang baris komentar (-- ...) LEBIH DULU sebelum split pada ';', supaya
    statement yang didahului baris komentar tidak ikut terbuang.
    """
    no_comments = "\n".join(
        ln for ln in sql.splitlines() if not ln.strip().startswith("--")
    )
    return [s.strip() for s in no_comments.split(";") if s.strip()]


def _table_exists(cur, table: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        "WHERE table_schema=DATABASE() AND table_name=%s", (table,))
    return cur.fetchone()[0] > 0


def _column_exists(cur, table: str, column: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM information_schema.columns "
        "WHERE table_schema=DATABASE() AND table_name=%s AND column_name=%s",
        (table, column))
    return cur.fetchone()[0] > 0


def _pre_migrate(cur) -> None:
    """Perbaiki skema lama SEBELUM menjalankan CREATE TABLE IF NOT EXISTS.

    Bersifat self-healing & idempotent: hanya bertindak bila perlu, sehingga
    aman dijalankan berulang dan pada database yang dibuat sebelum modalitas
    visual ditambahkan.
    """
    # 1) images.image_type -- tambah bila tabel ada tapi kolom belum ada
    if _table_exists(cur, "images") and not _column_exists(cur, "images", "image_type"):
        cur.execute("ALTER TABLE images ADD COLUMN image_type VARCHAR(32) NULL AFTER path")
        print("  migrasi: kolom images.image_type ditambahkan.")

    # 2) image_embeddings -- struktur lama (berbasis image_id) diganti versi
    #    case_id+filename. Tabel lama selalu kosong (embedding belum pernah
    #    dihitung), jadi aman di-drop; CREATE di bawah akan membuat versi baru.
    if _table_exists(cur, "image_embeddings") and not _column_exists(cur, "image_embeddings", "filename"):
        cur.execute("DROP TABLE image_embeddings")
        print("  migrasi: image_embeddings lama di-drop (akan dibuat ulang versi baru).")

    # 3) generated_clauses -- kolom baru (prompt/params/docx) untuk generasi klausul
    if _table_exists(cur, "generated_clauses"):
        for col, ddl in (("prompt", "ADD COLUMN prompt MEDIUMTEXT NULL"),
                         ("params_json", "ADD COLUMN params_json JSON NULL"),
                         ("docx_path", "ADD COLUMN docx_path VARCHAR(512) NULL")):
            if not _column_exists(cur, "generated_clauses", col):
                cur.execute(f"ALTER TABLE generated_clauses {ddl}")
                print(f"  migrasi: kolom generated_clauses.{col} ditambahkan.")


def init_schema(conn, schema_path: Path = SCHEMA_PATH) -> None:
    statements = _split_statements(schema_path.read_text(encoding="utf-8"))
    with conn.cursor() as cur:
        _pre_migrate(cur)                      # self-healing skema lama
        for stmt in statements:
            cur.execute(stmt)
    conn.commit()
    print(f"Skema dibuat/diperbarui dari {schema_path.name} ({len(statements)} statement).")


# --------------------------------------------------------------------------- #
# Referensi okupasi (okupasi.pdf -> tabel master)
# --------------------------------------------------------------------------- #
def load_okupasi_reference(conn, okupasi_pdf: Path) -> int:
    from ..extractors.okupasi_reference import OccupancyReference
    ref = OccupancyReference.from_pdf(okupasi_pdf)
    rows = []
    for c in ref.codes:
        k1 = c.k1 or (None, None)
        k2 = c.k2 or (None, None)
        k3 = c.k3 or (None, None)
        rows.append((c.kode, c.keterangan, int(c.is_heading),
                     k1[0], k1[1], k2[0], k2[1], k3[0], k3[1]))
    sql = """
        INSERT INTO okupasi_reference
            (kode, keterangan, is_heading, k1_bawah, k1_atas,
             k2_bawah, k2_atas, k3_bawah, k3_atas)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON DUPLICATE KEY UPDATE
            keterangan=VALUES(keterangan), is_heading=VALUES(is_heading),
            k1_bawah=VALUES(k1_bawah), k1_atas=VALUES(k1_atas),
            k2_bawah=VALUES(k2_bawah), k2_atas=VALUES(k2_atas),
            k3_bawah=VALUES(k3_bawah), k3_atas=VALUES(k3_atas)
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    print(f"Referensi okupasi dimuat: {len(rows)} kode.")
    return len(rows)


# --------------------------------------------------------------------------- #
# Simpan satu record kasus
# --------------------------------------------------------------------------- #
def save_record(conn, rec: dict) -> None:
    case_id = rec["case_id"]
    text = rec.get("text", {})
    visual = rec.get("visual", {})
    occ = rec.get("occupancy", {})
    label = rec.get("label", {})
    ent = text.get("entities", {}) or {}
    emb = text.get("embedding", {}) or {}

    with conn.cursor() as cur:
        # cases
        cur.execute(
            """INSERT INTO cases (case_id, nama_objek, status, missing)
               VALUES (%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE nama_objek=VALUES(nama_objek),
                   status=VALUES(status), missing=VALUES(missing)""",
            (case_id, rec.get("nama_objek", ""), rec.get("status", "partial"),
             _j(rec.get("missing", []))),
        )

        # bersihkan tabel anak agar idempotent (hindari duplikat saat re-load)
        for tbl in ("documents", "text_chunks", "images", "image_embeddings",
                    "occupancy_candidates"):
            cur.execute(f"DELETE FROM {tbl} WHERE case_id=%s", (case_id,))

        # documents
        docs = text.get("documents", []) or []
        if docs:
            cur.executemany(
                """INSERT INTO documents (case_id, filename, n_pages, method, n_ocr_pages)
                   VALUES (%s,%s,%s,%s,%s)""",
                [(case_id, d.get("filename"), d.get("n_pages"),
                  d.get("method"), d.get("n_ocr_pages")) for d in docs],
            )

        # text_entities
        cur.execute(
            """INSERT INTO text_entities
                 (case_id, okupasi_teks, jenis_konstruksi, kelas_konstruksi,
                  nilai_pertanggungan, catatan_surveyor)
               VALUES (%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE okupasi_teks=VALUES(okupasi_teks),
                  jenis_konstruksi=VALUES(jenis_konstruksi),
                  kelas_konstruksi=VALUES(kelas_konstruksi),
                  nilai_pertanggungan=VALUES(nilai_pertanggungan),
                  catatan_surveyor=VALUES(catatan_surveyor)""",
            (case_id, ent.get("okupasi_teks"), _j(ent.get("jenis_konstruksi")),
             ent.get("kelas_konstruksi"), ent.get("nilai_pertanggungan"),
             _j(ent.get("catatan_surveyor", []))),
        )

        # text_chunks
        chunks = text.get("chunks", []) or []
        if chunks:
            cur.executemany(
                """INSERT INTO text_chunks (case_id, chunk_index, chunk_id, text, n_words)
                   VALUES (%s,%s,%s,%s,%s)""",
                [(case_id, c.get("index"), c.get("chunk_id"),
                  c.get("text"), c.get("n_words")) for c in chunks],
            )

        # text_embeddings (IndoBERT)
        cur.execute(
            """INSERT INTO text_embeddings
                 (case_id, model_name, pooling, dim, n_tokens, n_windows,
                  vector_json, embedding_path, has_embedding)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE model_name=VALUES(model_name),
                  pooling=VALUES(pooling), dim=VALUES(dim), n_tokens=VALUES(n_tokens),
                  n_windows=VALUES(n_windows), vector_json=VALUES(vector_json),
                  embedding_path=VALUES(embedding_path), has_embedding=VALUES(has_embedding)""",
            (case_id, emb.get("model_name", ""), emb.get("pooling", "cls"),
             emb.get("dim", 768), emb.get("n_tokens"), emb.get("n_windows"),
             _j(emb.get("vector")), emb.get("embedding_path"),
             int(bool(emb.get("has_embedding")))),
        )

        # images
        imgs = visual.get("images", []) or []
        if imgs:
            cur.executemany(
                """INSERT INTO images
                     (case_id, filename, path, image_type, width, height, ok,
                      preprocessed_path, error)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                [(case_id, im.get("filename"), im.get("path"),
                  im.get("image_type", "unknown"), im.get("width"),
                  im.get("height"), int(bool(im.get("ok"))),
                  im.get("preprocessed_path"), im.get("error")) for im in imgs],
            )

        # visual embedding (ViT): agregat per kasus + per foto
        vemb = visual.get("embedding", {}) or {}
        cur.execute(
            """INSERT INTO visual_embeddings
                 (case_id, model_name, pooling, agg_method, dim, n_images,
                  vector_json, embedding_path, has_embedding)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE model_name=VALUES(model_name),
                  pooling=VALUES(pooling), agg_method=VALUES(agg_method),
                  dim=VALUES(dim), n_images=VALUES(n_images),
                  vector_json=VALUES(vector_json), embedding_path=VALUES(embedding_path),
                  has_embedding=VALUES(has_embedding)""",
            (case_id, vemb.get("model_name", ""), vemb.get("pooling", "cls"),
             vemb.get("agg_method", "mean"), vemb.get("dim", 768),
             vemb.get("n_images"), None, vemb.get("case_embedding_path"),
             int(bool(vemb.get("has_embedding")))),
        )
        vemb_imgs = vemb.get("images", []) or []
        if vemb_imgs:
            cur.executemany(
                """INSERT INTO image_embeddings
                     (case_id, filename, image_type, model_name, pooling, dim,
                      vector_json, embedding_path)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE image_type=VALUES(image_type),
                      model_name=VALUES(model_name), pooling=VALUES(pooling),
                      dim=VALUES(dim), embedding_path=VALUES(embedding_path)""",
                [(case_id, im.get("filename"), im.get("image_type"),
                  vemb.get("model_name", ""), vemb.get("pooling", "cls"),
                  im.get("dim"), None, im.get("embedding_path")) for im in vemb_imgs],
            )

        # occupancy_match
        cur.execute(
            """INSERT INTO occupancy_match
                 (case_id, query, query_source, kelas_konstruksi, matched,
                  matched_kode, matched_keterangan, score, rerank_score,
                  tarif_bawah, tarif_atas)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE query=VALUES(query),
                  query_source=VALUES(query_source),
                  kelas_konstruksi=VALUES(kelas_konstruksi), matched=VALUES(matched),
                  matched_kode=VALUES(matched_kode),
                  matched_keterangan=VALUES(matched_keterangan), score=VALUES(score),
                  rerank_score=VALUES(rerank_score), tarif_bawah=VALUES(tarif_bawah),
                  tarif_atas=VALUES(tarif_atas)""",
            (case_id, occ.get("query"), occ.get("query_source"),
             occ.get("kelas_konstruksi"), int(bool(occ.get("matched"))),
             occ.get("matched_kode"), occ.get("matched_keterangan"),
             occ.get("score"), occ.get("rerank_score"),
             occ.get("tarif_bawah"), occ.get("tarif_atas")),
        )

        # occupancy_candidates
        cands = occ.get("candidates", []) or []
        if cands:
            cur.executemany(
                """INSERT INTO occupancy_candidates
                     (case_id, rank_no, kode, keterangan, score, keyword_overlap, rerank_score)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                [(case_id, i + 1, c.get("kode"), c.get("keterangan"),
                  c.get("score"), c.get("keyword_overlap"), c.get("rerank_score"))
                 for i, c in enumerate(cands)],
            )

        # clause_selection (hasil mesin aturan)
        cs = rec.get("clause_selection")
        if cs:
            cur.execute(
                """INSERT INTO clause_selection
                     (case_id, kelas_risiko, risk_source, deductible, subjectivity,
                      extensions, exclusions, base_clauses, summary, rule_version)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE kelas_risiko=VALUES(kelas_risiko),
                      risk_source=VALUES(risk_source), deductible=VALUES(deductible),
                      subjectivity=VALUES(subjectivity), extensions=VALUES(extensions),
                      exclusions=VALUES(exclusions), base_clauses=VALUES(base_clauses),
                      summary=VALUES(summary), rule_version=VALUES(rule_version)""",
                (case_id, cs.get("kelas_risiko"), cs.get("risk_source"),
                 cs.get("deductible"), _j(cs.get("subjectivity", [])),
                 _j(cs.get("extensions", [])), _j(cs.get("exclusions", [])),
                 _j(cs.get("base_clauses", [])), cs.get("summary"),
                 cs.get("rule_version")),
            )

        # labels (ground truth BEQA)
        kelas = (label.get("kelas_risiko") or "").strip()
        cur.execute(
            """INSERT INTO labels (case_id, kelas_risiko, klausul_khusus, sumber_label)
               VALUES (%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE kelas_risiko=VALUES(kelas_risiko),
                  klausul_khusus=VALUES(klausul_khusus), sumber_label=VALUES(sumber_label)""",
            (case_id, kelas, label.get("klausul_khusus") or None,
             label.get("sumber_label", "BEQA")),
        )
    conn.commit()


def load_split(conn, manifest_path: Path) -> int:
    """Muat manifest pembagian dataset (output/dataset_split.json) ke dataset_split."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    method = manifest.get("method")
    seed = manifest.get("seed")
    ratio = manifest.get("ratio_test")
    rows = [
        (r["case_id"], r["split"], r.get("stratum"), r.get("dup_group"),
         int(bool(r.get("is_eligible"))), int(bool(r.get("has_label"))),
         method, seed, ratio)
        for r in manifest.get("rows", [])
    ]
    sql = """
        INSERT INTO dataset_split
            (case_id, split, stratum, dup_group, is_eligible, has_label,
             method, seed, ratio_test)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON DUPLICATE KEY UPDATE split=VALUES(split), stratum=VALUES(stratum),
            dup_group=VALUES(dup_group), is_eligible=VALUES(is_eligible),
            has_label=VALUES(has_label), method=VALUES(method),
            seed=VALUES(seed), ratio_test=VALUES(ratio_test)
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    n_train = sum(1 for r in manifest["rows"] if r["split"] == "train")
    n_test = sum(1 for r in manifest["rows"] if r["split"] == "test")
    print(f"Split dimuat: {len(rows)} kasus (train={n_train}, test={n_test}).")
    return len(rows)


# --------------------------------------------------------------------------- #
# Koneksi publik + penyimpan per-tahap (dipakai modul lain untuk live --to-db)
# --------------------------------------------------------------------------- #
def connect(create_db: bool = False):
    """Buka koneksi MySQL (wrapper publik dari _connect)."""
    return _connect(create_db=create_db)


def save_clause_selection(conn, case_id: str, cs: dict) -> None:
    """Upsert satu hasil pemilihan klausul (rule-based) ke tabel clause_selection."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO clause_selection
                 (case_id, kelas_risiko, risk_source, deductible, subjectivity,
                  extensions, exclusions, base_clauses, summary, rule_version)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE kelas_risiko=VALUES(kelas_risiko),
                  risk_source=VALUES(risk_source), deductible=VALUES(deductible),
                  subjectivity=VALUES(subjectivity), extensions=VALUES(extensions),
                  exclusions=VALUES(exclusions), base_clauses=VALUES(base_clauses),
                  summary=VALUES(summary), rule_version=VALUES(rule_version)""",
            (case_id, cs.get("kelas_risiko"), cs.get("risk_source"), cs.get("deductible"),
             _j(cs.get("subjectivity", [])), _j(cs.get("extensions", [])),
             _j(cs.get("exclusions", [])), _j(cs.get("base_clauses", [])),
             cs.get("summary"), cs.get("rule_version")),
        )
    conn.commit()


def save_train_instruction(conn, case_id: str, split, system_prompt: str,
                           user_prompt: str, target_output: str,
                           messages: list, source: str = "build_lora_data") -> None:
    """Upsert satu train instruction (contoh chat) ke tabel train_instructions."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO train_instructions
                 (case_id, split, system_prompt, user_prompt, target_output,
                  messages_json, source)
               VALUES (%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE split=VALUES(split),
                  system_prompt=VALUES(system_prompt), user_prompt=VALUES(user_prompt),
                  target_output=VALUES(target_output), messages_json=VALUES(messages_json),
                  source=VALUES(source)""",
            (case_id, split, system_prompt, user_prompt, target_output,
             _j(messages), source),
        )
    conn.commit()


def save_generated_clause(conn, case_id: str, klausul_text: str, prompt: str,
                          params: dict, docx_path: str | None,
                          model_name: str) -> None:
    """Simpan satu hasil generasi klausul (LLM+LoRA) ke tabel generated_clauses.

    INSERT baris baru (bukan upsert) agar riwayat tiap generasi terekam.
    """
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO generated_clauses
                 (case_id, klausul_text, prompt, params_json, docx_path, model_name)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            (case_id, klausul_text, prompt, _j(params), docx_path, model_name),
        )
    conn.commit()


def save_risk_classification(conn, case_id: str, kelas_risiko: str, probs: dict,
                             risk_vector_path: str | None, model_version: str) -> None:
    """Simpan hasil klasifikasi risiko (fusion). Hapus prediksi lama kasus lalu insert."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM risk_classification WHERE case_id=%s", (case_id,))
        cur.execute(
            """INSERT INTO risk_classification
                 (case_id, kelas_risiko, prob_low, prob_medium, prob_high,
                  risk_vector_path, model_version)
               VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (case_id, kelas_risiko, probs.get("low"), probs.get("medium"),
             probs.get("high"), risk_vector_path, model_version),
        )
    conn.commit()


def save_visual_attributes(conn, case_id: str, svi, dss, damage_level,
                           risk_visual, probs: dict, model_version: str) -> None:
    """Upsert atribut visual turunan (indeks kerentanan, skor keparahan, dll)."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO visual_attributes
                 (case_id, structural_vulnerability_index, damage_severity_score,
                  damage_level, risk_visual, prob_low, prob_medium, prob_high, model_version)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE
                  structural_vulnerability_index=VALUES(structural_vulnerability_index),
                  damage_severity_score=VALUES(damage_severity_score),
                  damage_level=VALUES(damage_level), risk_visual=VALUES(risk_visual),
                  prob_low=VALUES(prob_low), prob_medium=VALUES(prob_medium),
                  prob_high=VALUES(prob_high), model_version=VALUES(model_version)""",
            (case_id, svi, dss, damage_level, risk_visual,
             probs.get("low"), probs.get("medium"), probs.get("high"), model_version),
        )
    conn.commit()


def get_generated_latest(conn) -> dict:
    """Ambil klausul hasil generasi TERBARU per kasus dari generated_clauses."""
    out = {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT case_id, klausul_text FROM generated_clauses g "
            "WHERE created_at = (SELECT MAX(created_at) FROM generated_clauses "
            "                    WHERE case_id = g.case_id)")
        for case_id, text in cur.fetchall():
            out[case_id] = text
    return out


def get_similarity_map(conn) -> dict:
    """Ambil self_cosine per kasus dari clause_similarity."""
    out = {}
    with conn.cursor() as cur:
        cur.execute("SELECT case_id, self_cosine FROM clause_similarity")
        for case_id, c in cur.fetchall():
            out[case_id] = float(c) if c is not None else None
    return out


def save_evaluation(conn, row: dict) -> None:
    """Simpan satu penilaian pakar BEQA ke evaluation_log + perbarui skor_pakar.

    Idempoten per (case_id, evaluator): hapus penilaian lama penilai itu lalu insert.
    """
    cid, ev = row["case_id"], row.get("evaluator")
    with conn.cursor() as cur:
        cur.execute("DELETE FROM evaluation_log WHERE case_id=%s AND evaluator<=>%s", (cid, ev))
        cur.execute(
            """INSERT INTO evaluation_log
                 (case_id, evaluator, relevansi, spesifikasi, konsistensi,
                  kepatuhan, kelayakan, skor_total, catatan)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (cid, ev, row.get("relevansi"), row.get("spesifikasi"),
             row.get("konsistensi"), row.get("kepatuhan"), row.get("kelayakan"),
             row.get("skor_total"), row.get("catatan")),
        )
        # perbarui ringkasan skor pakar pada klausul hasil terbaru kasus ini
        if row.get("skor_total") is not None:
            cur.execute(
                "UPDATE generated_clauses SET skor_pakar=%s WHERE case_id=%s "
                "ORDER BY created_at DESC LIMIT 1", (row["skor_total"], cid))
    conn.commit()


def save_clause_similarity(conn, row: dict) -> None:
    """Upsert hasil evaluasi cosine similarity klausul ke tabel clause_similarity."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO clause_similarity
                 (case_id, split, self_cosine, baseline_cosine, margin, status,
                  better_than_baseline, embed_model, pooling, ref_len, gen_len)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE split=VALUES(split),
                  self_cosine=VALUES(self_cosine), baseline_cosine=VALUES(baseline_cosine),
                  margin=VALUES(margin), status=VALUES(status),
                  better_than_baseline=VALUES(better_than_baseline),
                  embed_model=VALUES(embed_model), pooling=VALUES(pooling),
                  ref_len=VALUES(ref_len), gen_len=VALUES(gen_len)""",
            (row["case_id"], row.get("split"), row.get("self_cosine"),
             row.get("baseline_cosine"), row.get("margin"), row.get("status"),
             int(bool(row.get("better_than_baseline"))) if row.get("better_than_baseline") is not None else None,
             row.get("embed_model"), row.get("pooling"),
             row.get("ref_len"), row.get("gen_len")),
        )
    conn.commit()


def load_all(conn, output_dir: Path) -> int:
    cases_dir = Path(output_dir) / "cases"
    files = sorted(cases_dir.glob("*.json"))
    n = 0
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        save_record(conn, rec)
        n += 1
        print(f"  tersimpan: {rec['case_id']}")
    print(f"Total {n} kasus tersimpan ke MySQL.")
    return n


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Penyimpanan MySQL hasil ekstraksi Tri-Modal.")
    ap.add_argument("--init", action="store_true", help="Buat database + skema.")
    ap.add_argument("--load", action="store_true", help="Muat output/cases/*.json ke MySQL.")
    ap.add_argument("--okupasi", help="Path okupasi.pdf untuk memuat tabel referensi.")
    ap.add_argument("--split", nargs="?", const="__default__",
                    help="Muat manifest split (default output/dataset_split.json).")
    ap.add_argument("--output", default=str(ROOT / "output"), help="Folder output ekstraksi.")
    args = ap.parse_args()

    if not (args.init or args.load or args.okupasi or args.split):
        ap.error("pilih minimal satu aksi: --init / --load / --okupasi / --split")

    conn = _connect(create_db=args.init)
    try:
        if args.init:
            init_schema(conn)
        if args.okupasi:
            load_okupasi_reference(conn, Path(args.okupasi).expanduser().resolve())
        if args.load:
            load_all(conn, Path(args.output).expanduser().resolve())
        if args.split:
            mpath = (Path(args.output).expanduser().resolve() / "dataset_split.json"
                     if args.split == "__default__"
                     else Path(args.split).expanduser().resolve())
            load_split(conn, mpath)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
