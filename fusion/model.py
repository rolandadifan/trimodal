"""
fusion/model.py
===============
Arsitektur CROSS-ATTENTION FUSION + RISK CLASSIFIER (Bab III tesis).

Alur (sesuai tesis):
  embedding teks (IndoBERT, 768)  ┐
  embedding visual (ViT, 768)     ├─ proyeksi ke d ─► token modalitas (3 token)
  fitur okupasi (kategori+numerik)┘
        │
        ▼  multi-head self-attention ANTAR-MODALITAS (cross-attention)
   representasi terfusi ─ mean-pool ─► RISK VECTOR (d)
        │
        ▼  fully-connected + softmax
   probabilitas kelas: low / medium / high   (dilatih dgn CROSS-ENTROPY)

Catatan desain (data kecil = 48 latih):
  * Encoder (IndoBERT/ViT) DIBEKUKAN: dipakai embedding pra-hitung, jadi hanya
    kepala fusi+classifier yang dilatih (sedikit parameter -> kurang overfit).
  * Dropout besar + dimensi kecil untuk regularisasi.

Butuh torch (pip install torch). File ini hanya definisi model; pelatihan di train.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn

RISK_CLASSES = ("low", "medium", "high")


class TriModalFusion(nn.Module):
    def __init__(self, text_dim: int = 768, visual_dim: int = 768,
                 occ_dim: int = 6, d: int = 128, n_heads: int = 4,
                 dropout: float = 0.3, n_classes: int = 3):
        super().__init__()
        self.d = d
        # Proyeksi tiap modalitas ke dimensi sama d
        self.proj_text = nn.Linear(text_dim, d)
        self.proj_visual = nn.Linear(visual_dim, d)
        self.proj_occ = nn.Linear(occ_dim, d)
        # Penanda jenis modalitas (type embedding) untuk 3 token
        self.type_emb = nn.Parameter(torch.zeros(3, d))
        nn.init.normal_(self.type_emb, std=0.02)
        self.in_drop = nn.Dropout(dropout)

        # Cross-attention antar-modalitas (self-attention atas 3 token modalitas)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.norm2 = nn.LayerNorm(d)

        # Classifier di atas risk vector
        self.head = nn.Sequential(
            nn.Linear(d, d // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d // 2, n_classes),
        )

    def forward(self, text, visual, occ, return_vector: bool = False):
        # text/visual/occ: (B, dim_*)
        t = self.proj_text(text)
        v = self.proj_visual(visual)
        o = self.proj_occ(occ)
        tokens = torch.stack([t, v, o], dim=1)            # (B, 3, d)
        tokens = self.in_drop(tokens + self.type_emb.unsqueeze(0))
        # cross-attention (residual + norm)
        attn_out, attn_w = self.attn(tokens, tokens, tokens, need_weights=True)
        x = self.norm1(tokens + attn_out)
        x = self.norm2(x + self.ff(x))
        risk_vector = x.mean(dim=1)                        # (B, d) fusi -> risk vector
        logits = self.head(risk_vector)                    # (B, n_classes)
        if return_vector:
            return logits, risk_vector, attn_w
        return logits
