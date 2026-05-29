"""
config.py
=========
Satu sumber konfigurasi untuk seluruh pipeline ekstraksi Tri-Modal Fusion.
Tidak ada logika ekstraksi di sini -- hanya path, konstanta, dan skema.

Override lewat environment variable bila perlu (mis. TRIMODAL_DATASET_DIR).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Path dasar
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

DATASET_DIR = Path(os.getenv("TRIMODAL_DATASET_DIR", ROOT / "dataset"))
# okupasi.pdf = referensi WAJIB untuk modalitas okupasi (SEOJK No.6/SEOJK.05/2017)
OKUPASI_PDF = Path(os.getenv("TRIMODAL_OKUPASI_PDF", DATASET_DIR / "okupasi.pdf"))
OUTPUT_DIR = Path(os.getenv("TRIMODAL_OUTPUT_DIR", ROOT / "output"))

# Subfolder standar di dalam tiap folder kasus
DOKUMEN_SUBDIR = "dokumen"   # PDF laporan survey / appraisal -> modalitas TEKS
FOTO_SUBDIR = "foto"         # gambar inspeksi lapangan       -> modalitas VISUAL
META_FILENAME = "meta.json"  # konteks okupasi manual + label ground-truth (opsional)

# --------------------------------------------------------------------------- #
# Ekstensi yang dikenali
# --------------------------------------------------------------------------- #
PDF_EXT = {".pdf"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Parameter teks (modalitas TEKS)
# --------------------------------------------------------------------------- #
@dataclass
class TextConfig:
    ocr_lang: str = "ind"            # bahasa OCR (butuh tesseract-ocr-ind)
    ocr_dpi: int = 220               # resolusi rasterisasi saat OCR
    # Ambang: jika teks native sebuah halaman < nilai ini -> halaman dianggap
    # hasil scan dan di-OCR.
    native_text_min_chars: int = 40
    max_ocr_pages: int = 0           # 0 = tanpa batas; >0 untuk membatasi (uji cepat)
    tessdata_prefix: str = os.getenv("TESSDATA_PREFIX", "")


# --------------------------------------------------------------------------- #
# Parameter visual (modalitas VISUAL)
# --------------------------------------------------------------------------- #
@dataclass
class VisualConfig:
    image_size: int = 224            # standar input Vision Transformer (ViT)
    # Normalisasi ImageNet (dipakai sebagian besar ViT pra-latih)
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    min_foto_per_case: int = 3       # kriteria kelengkapan sampel (Bab III)
    save_preprocessed: bool = True   # simpan tensor 224x224 (.npy) siap ViT
    # Embedding ViT sengaja DIPISAH dari ekstraksi: di-set True hanya bila
    # torch + bobot ViT tersedia (mis. di Macbook M1). Default False agar
    # pipeline ekstraksi tetap jalan tanpa dependensi berat.
    compute_vit_embedding: bool = False
    vit_model_name: str = "vit_base_patch16_224"


# --------------------------------------------------------------------------- #
# Parameter okupasi (modalitas OKUPASI -> referensi okupasi.pdf)
# --------------------------------------------------------------------------- #
@dataclass
class OccupancyConfig:
    okupasi_pdf: Path = OKUPASI_PDF
    top_k_candidates: int = 5        # jumlah kandidat kode okupasi yang disimpan
    min_match_score: float = 40.0    # ambang skor fuzzy (0-100) agar dianggap match
    # Kelas konstruksi default bila tak terdeteksi dari teks (1=tahan api .. 3=mudah terbakar)
    default_kelas_konstruksi: int = 2


# --------------------------------------------------------------------------- #
# Parameter chunking teks (untuk persiapan training)
# --------------------------------------------------------------------------- #
@dataclass
class ChunkConfig:
    chunk_size: int = 512            # perkiraan token per chunk (approx kata)
    chunk_overlap: int = 64
    enabled: bool = True


# --------------------------------------------------------------------------- #
# Skema kelas risiko (label dependen -- diisi/divalidasi tim BEQA)
# --------------------------------------------------------------------------- #
RISK_CLASSES = ("low", "medium", "high")


@dataclass
class PipelineConfig:
    dataset_dir: Path = DATASET_DIR
    output_dir: Path = OUTPUT_DIR
    text: TextConfig = field(default_factory=TextConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "cases").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "preprocessed_foto").mkdir(parents=True, exist_ok=True)
