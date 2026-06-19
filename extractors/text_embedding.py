"""
extractors/text_embedding.py
============================
MODALITAS TEKS -- TAHAP EMBEDDING (IndoBERT).

Melengkapi text_extractor.py (yang hanya menghasilkan teks mentah) dengan
representasi VEKTOR sesuai Bab III tesis: teks dokumen diproses model bahasa
berbasis transformer **IndoBERT**, lalu diambil **embedding token [CLS]** sebagai
representasi global dokumen untuk klasifikasi risiko naratif & fusi multimodal.

Sejalan dengan keputusan desain penulis pada modalitas visual (embed_with_vit
dipisah dari ekstraksi), penghitungan embedding teks juga DIPISAH: aktif hanya
bila TextEmbeddingConfig.compute_text_embedding=True (butuh torch + transformers).
Dengan begitu tahap ekstraksi inti tetap ringan dan portabel.

Alur:
  teks bersih (normalize_for_model)
    -> tokenizer IndoBERT (truncation 512, sliding window untuk dokumen panjang)
    -> forward AutoModel
    -> ambil [CLS] (atau mean-pool token) per jendela
    -> mean-pool antar-jendela  -> vektor 768-d
Hasil: vektor numerik (np.float32) yang SIAP difusikan dengan embedding visual
& okupasi pada tahap cross-attention.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .. import config
from ..utils.logging_conf import get_logger

log = get_logger(__name__)


@dataclasses.dataclass
class CaseTextEmbedding:
    """Hasil embedding teks satu kasus."""
    case_id: str
    model_name: str
    pooling: str
    dim: int
    n_tokens: int                       # total token (sebelum windowing)
    n_windows: int                      # jumlah jendela 512-token yang di-pool
    vector: np.ndarray | None = None    # (dim,) float32
    embedding_path: str | None = None   # lokasi .npy bila disimpan
    ok: bool = False
    error: str | None = None

    def as_metadata(self) -> dict:
        """Ringkasan TANPA vektor mentah (untuk disimpan di JSON record)."""
        return {
            "model_name": self.model_name,
            "pooling": self.pooling,
            "dim": self.dim,
            "n_tokens": self.n_tokens,
            "n_windows": self.n_windows,
            "embedding_path": self.embedding_path,
            "has_embedding": self.ok,
            "error": self.error,
        }


class TextEmbedder:
    """Encoder teks IndoBERT. Memuat model sekali (lazy) lalu dipakai ulang."""

    def __init__(self, cfg: config.TextEmbeddingConfig | None = None,
                 preprocessed_root: Path | None = None):
        self.cfg = cfg or config.TextEmbeddingConfig()
        self.preprocessed_root = preprocessed_root
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._device = None
        self._loaded = False

    # ----- pemuatan model (lazy, hanya saat benar-benar dipakai) ----- #
    def _resolve_device(self, torch) -> str:
        want = (self.cfg.device or "auto").lower()
        if want != "auto":
            return want
        if torch.cuda.is_available():
            return "cuda"
        # Apple Silicon (Macbook M1/M2) -> Metal Performance Shaders
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _ensure_model(self) -> bool:
        if self._loaded:
            return self._model is not None
        self._loaded = True
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # pragma: no cover
            log.warning(
                "transformers/torch tidak tersedia (%s). Embedding IndoBERT dilewati. "
                "Pasang dengan: pip install torch transformers", exc,
            )
            return False
        try:
            self._torch = torch
            self._device = self._resolve_device(torch)
            log.info("Memuat IndoBERT '%s' di device=%s ...",
                     self.cfg.model_name, self._device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
            self._model = AutoModel.from_pretrained(self.cfg.model_name)
            self._model.eval().to(self._device)
            # Sesuaikan dimensi sebenarnya dari konfigurasi model
            self.cfg.embedding_dim = int(self._model.config.hidden_size)
        except Exception as exc:  # pragma: no cover
            log.warning("Gagal memuat IndoBERT (%s). Embedding dilewati.", exc)
            self._model = None
            return False
        return True

    # ----- inti embedding ----- #
    def _pool_tokens(self, last_hidden, attention_mask):
        """[CLS] atau mean-pool token (masking padding) -> (batch, dim)."""
        torch = self._torch
        if self.cfg.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            return summed / counts
        # default: token [CLS] = posisi 0
        return last_hidden[:, 0, :]

    def embed_text(self, text: str) -> CaseTextEmbedding:
        cfg = self.cfg
        empty = CaseTextEmbedding(case_id="", model_name=cfg.model_name,
                                  pooling=cfg.pooling, dim=cfg.embedding_dim,
                                  n_tokens=0, n_windows=0)
        if not text or not text.strip():
            empty.error = "teks kosong"
            return empty
        if not self._ensure_model():
            empty.error = "model tidak tersedia"
            return empty

        torch = self._torch
        tok = self._tokenizer

        # Tokenisasi penuh (tanpa potong) untuk windowing manual dokumen panjang.
        ids = tok.encode(text, add_special_tokens=False)
        n_tokens = len(ids)
        max_len = cfg.max_length
        body = max_len - 2  # sisakan ruang untuk [CLS]/[SEP]

        # Bentuk daftar jendela token.
        if cfg.pool_long_document and n_tokens > body:
            windows = [ids[i:i + body] for i in range(0, n_tokens, body)]
        else:
            windows = [ids[:body]]

        cls_id = tok.cls_token_id
        sep_id = tok.sep_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

        vecs = []
        with torch.no_grad():
            for win in windows:
                seq = [cls_id] + win + [sep_id]
                attn = [1] * len(seq)
                # padding ke kelipatan tetap tidak perlu (satu jendela per forward)
                input_ids = torch.tensor([seq], device=self._device)
                attention = torch.tensor([attn], device=self._device)
                out = self._model(input_ids=input_ids, attention_mask=attention)
                pooled = self._pool_tokens(out.last_hidden_state, attention)
                vecs.append(pooled.squeeze(0).cpu().numpy())

        vec = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
        return CaseTextEmbedding(
            case_id="", model_name=cfg.model_name, pooling=cfg.pooling,
            dim=int(vec.shape[0]), n_tokens=n_tokens, n_windows=len(windows),
            vector=vec, ok=True,
        )

    def embed_case(self, case_id: str, text: str) -> CaseTextEmbedding:
        res = self.embed_text(text)
        res.case_id = case_id
        if res.ok and self.cfg.save_embedding and self.preprocessed_root is not None:
            try:
                self.preprocessed_root.mkdir(parents=True, exist_ok=True)
                npy = self.preprocessed_root / f"{case_id}.npy"
                np.save(npy, res.vector)
                res.embedding_path = str(npy)
            except Exception as exc:
                log.warning("  gagal menyimpan embedding teks '%s': %s", case_id, exc)
        if res.ok:
            log.info("  embedding teks '%s': dim=%d, %d token -> %d jendela (%s)",
                     case_id, res.dim, res.n_tokens, res.n_windows, res.pooling)
        else:
            log.info("  embedding teks '%s' dilewati: %s", case_id, res.error)
        return res
