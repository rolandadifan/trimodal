"""
preprocessing/text_cleaning.py
==============================
Pembersihan teks mentah hasil ekstraksi sebelum analisis entitas / chunking.

Mengikuti Bab III tesis: cleaning karakter non-relevan, case folding, normalisasi
spasi, tokenisasi ringan. Stopword removal & stemming SENGAJA tidak dilakukan
karena model transformer (indoBERT) mempertahankan konteks semantik utuh.

Disediakan dua varian:
  - clean_for_entities : pertahankan angka/simbol penting (Rp, %, koma) untuk
                         ekstraksi nilai pertanggungan dsb.
  - normalize_for_model: bentuk lebih bersih (case-folded) untuk embedding teks.
"""

from __future__ import annotations

import re

_MULTISPACE = re.compile(r"[ \t\u00a0]+")
_MULTINEWLINE = re.compile(r"\n{3,}")
# Karakter "sampah" hasil OCR yang aman dibuang
_OCR_NOISE = re.compile(r"[•·▪◦|]")


def basic_clean(text: str) -> str:
    """Normalisasi whitespace & buang noise OCR ringan. Struktur baris dijaga."""
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = _OCR_NOISE.sub(" ", text)
    # Rapikan spasi per baris, lalu rapikan baris kosong berlebih
    lines = [_MULTISPACE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTINEWLINE.sub("\n\n", text)
    return text.strip()


def clean_for_entities(text: str) -> str:
    """Versi untuk ekstraksi entitas: angka, 'Rp', titik/koma dipertahankan."""
    return basic_clean(text)


def normalize_for_model(text: str) -> str:
    """Versi untuk embedding teks: case folding + buang karakter non-alfanumerik
    selain pemisah angka. Cocok sebagai input tokenizer transformer."""
    text = basic_clean(text).lower()
    # Pertahankan huruf, angka, spasi, dan pemisah angka (titik/koma)
    text = re.sub(r"[^a-z0-9\s.,%/-]", " ", text)
    text = _MULTISPACE.sub(" ", text)
    return text.strip()
