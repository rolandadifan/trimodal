#!/usr/bin/env python3
"""
main.py
=======
Entry point TIPIS untuk tahap EKSTRAKSI data Tri-Modal Fusion.

Tidak ada logika ekstraksi di file ini. Tugasnya hanya:
  - membaca argumen CLI,
  - menyusun PipelineConfig,
  - menjalankan ExtractionPipeline.

Seluruh ekstraksi berada di modul terpisah:
  extractors/      -> text_extractor, visual_extractor, occupancy_extractor, okupasi_reference
  preprocessing/   -> text_cleaning, entity_extraction
  pipeline/        -> chunking, dataset_builder, runner

Contoh:
    # dijalankan sebagai modul dari folder induk (yang memuat folder 'trimodal'):
    python -m trimodal.main --dataset trimodal/dataset --okupasi trimodal/dataset/okupasi.pdf

    # batasi OCR untuk uji cepat & set lokasi data bahasa OCR:
    TESSDATA_PREFIX=/path/tessdata python -m trimodal.main --max-ocr-pages 3

Tahap LoRA/fine-tuning TIDAK dijalankan di sini (sesuai ruang lingkup saat ini).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

# --------------------------------------------------------------------------- #
# Bootstrap: dukung DUA cara menjalankan
#   (a) python -m trimodal.main      -> dari folder INDUK paket
#   (b) python main.py               -> dari DALAM folder paket itu sendiri
# Pada cara (b), Python menjalankan file sebagai skrip lepas sehingga relative
# import gagal. Blok ini menambahkan folder induk ke sys.path dan menetapkan
# __package__ sesuai nama folder, agar relative import tetap bekerja.
# Syarat: folder paket bernama identifier Python yang valid (mis. "trimodal").
# --------------------------------------------------------------------------- #
if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name

from . import config
from .pipeline.runner import ExtractionPipeline
from .utils.logging_conf import get_logger

log = get_logger(__name__)


def _find_okupasi(cfg: config.PipelineConfig) -> Path:
    """Cari okupasi.pdf di lokasi-lokasi umum bila tidak ditentukan via --okupasi."""
    candidates = [
        cfg.dataset_dir / "okupasi.pdf",          # di dalam dataset/
        config.ROOT / "okupasi.pdf",              # di root proyek (sebelah main.py)
        cfg.dataset_dir.parent / "okupasi.pdf",   # induk dataset
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return cfg.dataset_dir / "okupasi.pdf"         # fallback; error jelas bila tak ada


def build_config(args: argparse.Namespace) -> config.PipelineConfig:
    cfg = config.PipelineConfig()
    if args.dataset:
        cfg.dataset_dir = Path(args.dataset).expanduser().resolve()
    if args.output:
        cfg.output_dir = Path(args.output).expanduser().resolve()
    if args.okupasi:
        cfg.occupancy.okupasi_pdf = Path(args.okupasi).expanduser().resolve()
    else:
        cfg.occupancy.okupasi_pdf = _find_okupasi(cfg)
    if args.max_ocr_pages is not None:
        cfg.text.max_ocr_pages = args.max_ocr_pages
    if args.tessdata:
        cfg.text.tessdata_prefix = args.tessdata
    if args.no_preprocess_foto:
        cfg.visual.save_preprocessed = False
    if args.embed_text:
        cfg.text_embedding.compute_text_embedding = True
    if args.indobert:
        cfg.text_embedding.model_name = args.indobert
    if args.embed_image:
        cfg.visual.compute_vit_embedding = True
    if args.vit_model:
        cfg.visual.vit_model_name = args.vit_model
    if args.augment:
        cfg.visual.augment = True
    if args.to_db:
        cfg.to_db = True
    return cfg


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Tahap ekstraksi data Tri-Modal Fusion (teks, visual, okupasi)."
    )
    ap.add_argument("--dataset", help="Folder dataset (berisi folder kasus).")
    ap.add_argument("--okupasi", help="Path okupasi.pdf (referensi modalitas okupasi).")
    ap.add_argument("--output", help="Folder output hasil ekstraksi.")
    ap.add_argument("--max-ocr-pages", type=int, default=None,
                    help="Batasi jumlah halaman OCR per dokumen (0=tanpa batas).")
    ap.add_argument("--tessdata", help="Path TESSDATA_PREFIX untuk bahasa OCR.")
    ap.add_argument("--no-preprocess-foto", action="store_true",
                    help="Lewati penyimpanan tensor 224x224 (hanya catat metadata foto).")
    ap.add_argument("--embed-text", action="store_true",
                    help="Hitung embedding teks IndoBERT (token CLS). Butuh torch+transformers.")
    ap.add_argument("--indobert", help="Override nama model IndoBERT "
                    "(default indobenchmark/indobert-base-p1).")
    ap.add_argument("--embed-image", action="store_true",
                    help="Hitung embedding visual ViT (token CLS) per foto + agregat kasus. "
                         "Butuh torch+timm.")
    ap.add_argument("--vit-model", help="Override nama model ViT (default vit_base_patch16_224).")
    ap.add_argument("--augment", action="store_true",
                    help="Aktifkan augmentasi/rotasi ringan pada tensor foto (untuk data latih).")
    ap.add_argument("--to-db", action="store_true",
                    help="Simpan tiap kasus LANGSUNG ke MySQL saat diekstrak (butuh pymysql; "
                         "kredensial via env MYSQL_HOST/PORT/USER/PASSWORD/DB).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    log.info("Dataset : %s", cfg.dataset_dir)
    log.info("Okupasi : %s", cfg.occupancy.okupasi_pdf)
    log.info("Output  : %s", cfg.output_dir)
    pipeline = ExtractionPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
