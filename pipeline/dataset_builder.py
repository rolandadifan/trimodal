"""
pipeline/dataset_builder.py
==========================
Menyatukan hasil ketiga modalitas (teks, visual, okupasi) + label menjadi satu
record per kasus yang SIAP untuk tahap training/fine-tuning.

Setiap modalitas tetap diproses terpisah (oleh extractor masing-masing), namun
disinkronkan di sini berdasarkan case_id. Builder TIDAK melakukan ekstraksi;
ia hanya merakit dan menentukan status kelengkapan sampel.

Keluaran:
  - record per kasus (dict) -> output/cases/<case_id>.json
  - dataset gabungan        -> output/dataset.jsonl
  - (opsional) format instruksi untuk LoRA -> output/train_instruction.jsonl
    (DISIAPKAN saja; proses fine-tuning belum dijalankan)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from .. import config
from ..extractors.occupancy_extractor import CaseOccupancy
from ..extractors.text_extractor import CaseText
from ..extractors.visual_extractor import CaseVisual
from ..preprocessing.entity_extraction import RiskEntities
from ..pipeline.chunking import TextChunk
from ..utils.io import read_json
from ..utils.logging_conf import get_logger

log = get_logger(__name__)


def _load_label(meta_path: Path) -> dict:
    """Ambil label ground-truth dari meta.json bila ada (kelas risiko + klausul)."""
    label = {"kelas_risiko": "", "klausul_khusus": "", "sumber_label": "BEQA"}
    if meta_path.exists():
        try:
            meta = read_json(meta_path)
            lbl = meta.get("label") or {}
            label.update({k: lbl.get(k, label[k]) for k in label})
        except Exception as exc:
            log.warning("  gagal baca label dari %s: %s", meta_path, exc)
    return label


def build_record(
    case_id: str,
    name: str,
    text: CaseText,
    entities: RiskEntities,
    chunks: list[TextChunk],
    visual: CaseVisual,
    occupancy: CaseOccupancy,
    meta_path: Path,
    cfg: config.PipelineConfig,
    text_embedding=None,
    visual_embedding=None,
) -> dict:
    label = _load_label(meta_path)

    # Tentukan kelengkapan sampel (kriteria Bab III)
    missing: list[str] = []
    if visual.n_images < cfg.visual.min_foto_per_case:
        missing.append(f"foto<{cfg.visual.min_foto_per_case}")
    if text.n_documents == 0:
        missing.append("tanpa_dokumen")
    if not occupancy.matched:
        missing.append("okupasi_tak_match")
    if not (label["kelas_risiko"] and label["klausul_khusus"]):
        missing.append("label_belum_lengkap")
    status = "complete" if not missing else "partial"

    return {
        "case_id": case_id,
        "nama_objek": name,
        "status": status,
        "missing": missing,
        # ---- MODALITAS TEKS ----
        "text": {
            "n_documents": text.n_documents,
            "source_method": text.source_method,
            "documents": [
                {"filename": d.filename, "n_pages": d.n_pages,
                 "method": d.method, "n_ocr_pages": d.n_ocr_pages}
                for d in text.documents
            ],
            "entities": dataclasses.asdict(entities),
            "n_chunks": len(chunks),
            "chunks": [dataclasses.asdict(c) for c in chunks],
            # Embedding IndoBERT (token CLS). Vektor mentah TIDAK ditaruh di JSON
            # (disimpan terpisah sebagai .npy / di kolom DB); di sini hanya metadata.
            "embedding": (text_embedding.as_metadata()
                          if text_embedding is not None else
                          {"has_embedding": False, "model_name": cfg.text_embedding.model_name,
                           "dim": cfg.text_embedding.embedding_dim, "pooling": cfg.text_embedding.pooling,
                           "embedding_path": None,
                           "note": "compute_text_embedding=False (aktifkan untuk menjalankan IndoBERT)"}),
        },
        # ---- MODALITAS VISUAL ----
        "visual": {
            "n_images": visual.n_images,
            "images": [dataclasses.asdict(im) for im in visual.images],
            # Embedding ViT (token CLS) + agregat per kasus. Vektor mentah disimpan
            # terpisah (.npy / kolom DB); di sini hanya metadata.
            "embedding": (visual_embedding.as_metadata()
                          if visual_embedding is not None else
                          {"has_embedding": False, "model_name": cfg.visual.vit_model_name,
                           "dim": cfg.visual.embedding_dim, "pooling": cfg.visual.vit_pooling,
                           "agg_method": cfg.visual.agg_method, "case_embedding_path": None,
                           "images": [],
                           "note": "compute_vit_embedding=False (aktifkan --embed-image untuk ViT)"}),
        },
        # ---- MODALITAS OKUPASI (referensi okupasi.pdf) ----
        "occupancy": dataclasses.asdict(occupancy),
        # ---- LABEL (ground truth BEQA) ----
        "label": label,
    }


def to_instruction_example(record: dict) -> dict | None:
    """Format record menjadi contoh instruksi (input->output) untuk LoRA.

    DISIAPKAN saja. Hanya menghasilkan contoh bila label klausul sudah terisi.
    Proses fine-tuning TIDAK dijalankan pada tahap ini.
    """
    label = record.get("label", {})
    if not label.get("klausul_khusus"):
        return None
    ent = record["text"]["entities"]
    occ = record["occupancy"]
    prompt = (
        "Susun draft klausul khusus underwriting asuransi harta benda "
        "berdasarkan profil risiko berikut:\n"
        f"- Okupasi: {ent.get('okupasi_teks')}\n"
        f"- Kode okupasi (SEOJK 6/2017): {occ.get('matched_kode')} "
        f"({occ.get('matched_keterangan')})\n"
        f"- Kelas konstruksi: {occ.get('kelas_konstruksi')}\n"
        f"- Tarif premi (per-mil): {occ.get('tarif_bawah')}-{occ.get('tarif_atas')}\n"
        f"- Nilai pertanggungan: {ent.get('nilai_pertanggungan')}\n"
        f"- Kelas risiko: {label.get('kelas_risiko')}\n"
    )
    return {
        "case_id": record["case_id"],
        "instruction": prompt,
        "output": label["klausul_khusus"],
    }
