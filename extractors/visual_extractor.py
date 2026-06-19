"""
extractors/visual_extractor.py
==============================
MODALITAS VISUAL.

Bertugas TUNGGAL: memuat foto inspeksi di folder foto/ sebuah kasus, memvalidasi,
lalu melakukan pra-pemrosesan standar input Vision Transformer (resize 224x224 +
normalisasi ImageNet). Hasilnya berupa tensor numerik (.npy) yang SIAP dimasukkan
ke ViT pada tahap berikutnya.

CATATAN DESAIN:
  Penghitungan embedding ViT sengaja DIPISAH dari ekstraksi (lihat embed_with_vit).
  Tahap ekstraksi hanya menyiapkan tensor; embedding dijalankan pada lingkungan
  ber-GPU (mis. Macbook M1) saat dependensi berat (torch + bobot ViT) tersedia.
  Dengan begitu pipeline ekstraksi tetap ringan dan dapat dijalankan di mana saja.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .. import config
from ..utils.io import list_files
from ..utils.logging_conf import get_logger

log = get_logger(__name__)


# Leksikon untuk menebak JENIS foto sesuai Bab III (eksterior, interior,
# proteksi kebakaran, lingkungan). Best-effort dari nama file; "unknown" bila
# tak terdeteksi (banyak file bernama generik foto1..N).
_TYPE_KEYWORDS = {
    "eksterior": ("ekster", "exterior", "tampak", "depan", "fasad", "facade", "gedung", "atap", "roof"),
    "interior": ("interior", "dalam", "ruang", "lobby", "lobi", "lift", "plafon", "lantai", "kamar", "office"),
    "proteksi_kebakaran": ("apar", "hydrant", "hidran", "fire", "kebakaran", "sprinkler", "smoke", "alarm", "proteksi"),
    "lingkungan": ("lingkungan", "sekitar", "jalan", "akses", "halaman", "parkir", "environment"),
}


def classify_image_type(filename: str) -> str:
    low = filename.lower()
    for t, kws in _TYPE_KEYWORDS.items():
        if any(k in low for k in kws):
            return t
    return "unknown"


@dataclasses.dataclass
class ImageRecord:
    filename: str
    path: str
    width: int
    height: int
    ok: bool
    image_type: str = "unknown"        # eksterior|interior|proteksi_kebakaran|lingkungan|unknown
    preprocessed_path: str | None = None
    error: str | None = None


@dataclasses.dataclass
class CaseVisual:
    case_id: str
    images: list[ImageRecord]

    @property
    def n_images(self) -> int:
        return sum(1 for im in self.images if im.ok)


class VisualExtractor:
    def __init__(self, cfg: config.VisualConfig | None = None,
                 preprocessed_root: Path | None = None):
        self.cfg = cfg or config.VisualConfig()
        self.preprocessed_root = preprocessed_root

    def _preprocess_array(self, img: Image.Image, augment: bool = False) -> np.ndarray:
        """Resize 224x224 -> [0,1] -> normalisasi ImageNet -> CHW float32.

        Bila augment=True, terapkan rotasi ringan (Bab III) untuk memperkaya data
        latih. Untuk ekstraksi fitur deterministik, augment=False (default).
        """
        size = self.cfg.image_size
        img = ImageOps.exif_transpose(img).convert("RGB")
        if augment and self.cfg.augment:
            import random
            deg = random.uniform(-self.cfg.augment_rotation_deg, self.cfg.augment_rotation_deg)
            img = img.rotate(deg, resample=Image.BILINEAR, expand=False)
        img = img.resize((size, size))
        arr = np.asarray(img, dtype=np.float32) / 255.0           # HWC, [0,1]
        mean = np.array(self.cfg.mean, dtype=np.float32)
        std = np.array(self.cfg.std, dtype=np.float32)
        arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1))                       # CHW

    def extract_case(self, case_id: str, foto_dir: Path) -> CaseVisual:
        records: list[ImageRecord] = []
        files = list_files(foto_dir, config.IMG_EXT)
        out_dir = None
        if self.cfg.save_preprocessed and self.preprocessed_root is not None:
            out_dir = self.preprocessed_root / case_id
            out_dir.mkdir(parents=True, exist_ok=True)

        for idx, p in enumerate(files, 1):
            try:
                with Image.open(p) as img:
                    w, h = img.size
                    rec = ImageRecord(filename=p.name, path=str(p),
                                      width=w, height=h, ok=True,
                                      image_type=classify_image_type(p.name))
                    if out_dir is not None:
                        arr = self._preprocess_array(img)
                        npy = out_dir / f"foto{idx}.npy"
                        np.save(npy, arr)
                        rec.preprocessed_path = str(npy)
                records.append(rec)
            except Exception as exc:
                log.warning("  gagal memuat foto %s: %s", p.name, exc)
                records.append(ImageRecord(filename=p.name, path=str(p),
                                           width=0, height=0, ok=False,
                                           error=str(exc)))

        n_ok = sum(1 for r in records if r.ok)
        if n_ok < self.cfg.min_foto_per_case:
            log.warning("  kasus '%s' hanya punya %d foto valid (min %d)",
                        case_id, n_ok, self.cfg.min_foto_per_case)
        else:
            log.info("  kasus '%s': %d foto valid (pra-proses=%s)",
                     case_id, n_ok, bool(out_dir))
        return CaseVisual(case_id=case_id, images=records)

    # ----- Opsional, dijalankan terpisah di tahap lanjutan ----- #
    def embed_with_vit(self, case: CaseVisual):  # pragma: no cover
        """Hitung embedding ViT dari tensor pra-proses.

        Dipanggil HANYA pada tahap lanjutan saat torch + bobot ViT tersedia.
        Sengaja dibiarkan terpisah dari pipeline ekstraksi inti.
        """
        if not self.cfg.compute_vit_embedding:
            raise RuntimeError("compute_vit_embedding=False; aktifkan di config dulu.")
        try:
            import timm
            import torch
        except Exception as exc:
            raise RuntimeError(
                "Butuh torch + timm untuk embedding ViT. "
                "Jalankan tahap ini di lingkungan ber-GPU."
            ) from exc
        model = timm.create_model(self.cfg.vit_model_name, pretrained=True, num_classes=0)
        model.eval()
        embeddings = {}
        with torch.no_grad():
            for rec in case.images:
                if not rec.ok or not rec.preprocessed_path:
                    continue
                arr = np.load(rec.preprocessed_path)
                t = torch.from_numpy(arr).unsqueeze(0)
                embeddings[rec.filename] = model(t).squeeze(0).cpu().numpy()
        return embeddings
