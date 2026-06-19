"""
extractors/visual_embedding.py
==============================
MODALITAS VISUAL -- TAHAP EMBEDDING (Vision Transformer / ViT).

Melengkapi visual_extractor.py (yang menyiapkan tensor 224x224) dengan
representasi VEKTOR sesuai Bab III tesis: tiap foto inspeksi diproses
**Vision Transformer (vit_base_patch16_224)** -- citra dibagi menjadi patch,
di-linear-projection menjadi vektor embedding, ditambah positional encoding,
lalu multi-head self-attention menghasilkan representasi global lewat **token
[CLS]**. Output = embedding visual (vektor numerik) per foto, lalu diagregasi
(mean-pool) menjadi satu embedding visual per kasus untuk difusikan dengan
modalitas teks & okupasi.

Sejalan dengan modalitas teks (IndoBERT), penghitungan embedding ViT DIPISAH
dari ekstraksi tensor: aktif hanya bila VisualConfig.compute_vit_embedding=True
(butuh torch + timm). Jadi tahap ekstraksi inti tetap ringan & portabel.

Catatan ruang lingkup: atribut turunan (indeks kerentanan struktur, skor tingkat
keparahan kerusakan) dan klasifikasi risiko visual (low/medium/high) adalah
KELUARAN classifier tahap pelatihan (butuh label) -- bukan bagian ekstraksi
fitur ini. Modul ini menghasilkan FITUR (embedding) yang menjadi input-nya.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .. import config
from ..utils.logging_conf import get_logger

log = get_logger(__name__)


@dataclasses.dataclass
class ImageEmbedding:
    filename: str
    image_type: str
    dim: int
    vector: np.ndarray | None = None
    embedding_path: str | None = None


@dataclasses.dataclass
class CaseVisualEmbedding:
    """Embedding visual satu kasus: per-foto + agregat kasus."""
    case_id: str
    model_name: str
    pooling: str
    agg_method: str
    dim: int
    n_images: int
    images: list[ImageEmbedding] = dataclasses.field(default_factory=list)
    case_vector: np.ndarray | None = None     # (dim,) agregasi antar-foto
    case_embedding_path: str | None = None
    ok: bool = False
    error: str | None = None

    def as_metadata(self) -> dict:
        """Ringkasan TANPA vektor mentah (untuk record JSON)."""
        return {
            "model_name": self.model_name,
            "pooling": self.pooling,
            "agg_method": self.agg_method,
            "dim": self.dim,
            "n_images": self.n_images,
            "case_embedding_path": self.case_embedding_path,
            "has_embedding": self.ok,
            "error": self.error,
            "images": [
                {"filename": im.filename, "image_type": im.image_type,
                 "dim": im.dim, "embedding_path": im.embedding_path}
                for im in self.images
            ],
        }


class VisualEmbedder:
    """Encoder visual ViT. Model dimuat sekali (lazy) lalu dipakai ulang."""

    def __init__(self, cfg: config.VisualConfig | None = None,
                 embedding_root: Path | None = None):
        self.cfg = cfg or config.VisualConfig()
        self.embedding_root = embedding_root
        self._model = None
        self._torch = None
        self._device = None
        self._loaded = False

    def _resolve_device(self, torch) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _ensure_model(self) -> bool:
        if self._loaded:
            return self._model is not None
        self._loaded = True
        try:
            import timm
            import torch
        except Exception as exc:  # pragma: no cover
            log.warning(
                "timm/torch tidak tersedia (%s). Embedding ViT dilewati. "
                "Pasang dengan: pip install torch timm", exc,
            )
            return False
        try:
            self._torch = torch
            self._device = self._resolve_device(torch)
            log.info("Memuat ViT '%s' di device=%s ...", self.cfg.vit_model_name, self._device)
            # num_classes=0 -> keluarkan fitur (pooled), bukan logit klasifikasi
            self._model = timm.create_model(
                self.cfg.vit_model_name, pretrained=True, num_classes=0)
            self._model.eval().to(self._device)
            if hasattr(self._model, "num_features"):
                self.cfg.embedding_dim = int(self._model.num_features)
        except Exception as exc:  # pragma: no cover
            log.warning("Gagal memuat ViT (%s). Embedding dilewati.", exc)
            self._model = None
            return False
        return True

    def _embed_tensor(self, arr: np.ndarray) -> np.ndarray:
        """arr CHW (hasil pra-proses) -> vektor fitur (dim,)."""
        torch = self._torch
        t = torch.from_numpy(arr).unsqueeze(0).to(self._device)
        with torch.no_grad():
            if self.cfg.vit_pooling == "cls" and hasattr(self._model, "forward_features"):
                feats = self._model.forward_features(t)   # (1, tokens, dim) atau (1, dim)
                if feats.dim() == 3:
                    vec = feats[:, 0, :]                   # token [CLS]
                else:
                    vec = feats
            else:
                vec = self._model(t)                      # pooled features (1, dim)
                if vec.dim() == 3:
                    vec = vec.mean(dim=1)
        return vec.squeeze(0).float().cpu().numpy()

    def embed_case(self, case_visual) -> CaseVisualEmbedding:
        """Hitung embedding ViT untuk seluruh foto valid sebuah kasus + agregat."""
        cfg = self.cfg
        res = CaseVisualEmbedding(
            case_id=case_visual.case_id, model_name=cfg.vit_model_name,
            pooling=cfg.vit_pooling, agg_method=cfg.agg_method,
            dim=cfg.embedding_dim, n_images=0)

        valid = [r for r in case_visual.images if r.ok and r.preprocessed_path]
        if not valid:
            res.error = "tak ada tensor foto"
            log.info("  embedding visual '%s' dilewati: %s", res.case_id, res.error)
            return res
        if not self._ensure_model():
            res.error = "model ViT tidak tersedia"
            log.info("  embedding visual '%s' dilewati: %s", res.case_id, res.error)
            return res

        out_dir = None
        if cfg.save_embedding and self.embedding_root is not None:
            out_dir = self.embedding_root / res.case_id
            out_dir.mkdir(parents=True, exist_ok=True)

        vecs = []
        for rec in valid:
            try:
                arr = np.load(rec.preprocessed_path)
                v = self._embed_tensor(arr).astype(np.float32)
            except Exception as exc:
                log.warning("  gagal embedding foto %s: %s", rec.filename, exc)
                continue
            path = None
            if out_dir is not None:
                p = out_dir / (Path(rec.filename).stem + ".npy")
                np.save(p, v)
                path = str(p)
            res.images.append(ImageEmbedding(
                filename=rec.filename, image_type=getattr(rec, "image_type", "unknown"),
                dim=int(v.shape[0]), vector=v, embedding_path=path))
            vecs.append(v)

        if not vecs:
            res.error = "semua foto gagal di-embed"
            return res

        stack = np.stack(vecs, axis=0)
        case_vec = (np.mean(stack, axis=0) if cfg.agg_method == "mean"
                    else np.max(stack, axis=0)).astype(np.float32)
        res.case_vector = case_vec
        res.dim = int(case_vec.shape[0])
        res.n_images = len(vecs)
        res.ok = True
        if out_dir is not None:
            cp = out_dir / "_case.npy"
            np.save(cp, case_vec)
            res.case_embedding_path = str(cp)
        log.info("  embedding visual '%s': %d foto -> agregat dim=%d (%s, pool=%s)",
                 res.case_id, res.n_images, res.dim, cfg.agg_method, cfg.vit_pooling)
        return res
