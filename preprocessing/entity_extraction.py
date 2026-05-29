"""
preprocessing/entity_extraction.py
==================================
Ekstraksi atribut risiko dari teks dokumen survey/appraisal/SPPA/penawaran.

Atribut yang diambil (sesuai Bab III tesis):
  - okupasi_teks        : deskripsi penggunaan bangunan (untuk modalitas okupasi)
  - jenis_konstruksi    : material lantai/dinding/atap/kerangka
  - kelas_konstruksi    : 1/2/3 (heuristik dari material) -> dipakai untuk tarif okupasi
  - nilai_pertanggungan : total harga pertanggungan (IDR)
  - catatan_surveyor    : catatan/temuan risiko di lapangan

Berbasis pola (rule/regex) karena dokumen punya struktur form yang relatif tetap.
Bersifat best-effort: field yang tak ditemukan dibiarkan None, tidak mengarang.
"""

from __future__ import annotations

import dataclasses
import re

from ..utils.logging_conf import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Pola
# --------------------------------------------------------------------------- #
# Nilai uang Indonesia: Rp. 6.000.000.000  /  Rp 978.000.000
# (tanpa \s di grup tangkap agar berhenti di spasi/baris, hindari sambung antar-angka)
_MONEY = re.compile(r"Rp\.?\s*([0-9](?:[0-9.]{5,}[0-9]))", re.IGNORECASE)

# Okupasi / penggunaan bangunan
_OKUPASI_PATTERNS = [
    re.compile(r"PENGGUNAAN BANGUNAN\s*\(?OKUPASI\)?\s*[:\-]?\s*(.+)", re.IGNORECASE),
    re.compile(r"\bOKUPASI\b\s*[:\-]\s*(.+)", re.IGNORECASE),
    re.compile(r"Bidang Usaha\s*/?\s*Kegiatan\s*[:\-]?\s*(.+)", re.IGNORECASE),
    re.compile(r"Jenis Properti\s*[:\-]?\s*(.+)", re.IGNORECASE),
    re.compile(r"Penggunaan Bangunan\s*[:\-]?\s*(.+)", re.IGNORECASE),
]

# Material konstruksi (form SPPA "URAIAN OBJEK PERTANGGUNGAN")
_MATERIAL_PATTERNS = {
    "lantai": re.compile(r"\bLantai\b\s*[:\-]?\s*([A-Za-z ]{2,20})", re.IGNORECASE),
    "dinding": re.compile(r"\bDinding\b\s*[:\-]?\s*([A-Za-z ]{2,20})", re.IGNORECASE),
    "atap": re.compile(r"\bAtap\b\s*[:\-]?\s*([A-Za-z ]{2,20})", re.IGNORECASE),
    "kerangka": re.compile(r"Kerangka\s*Atap\s*[:\-]?\s*([A-Za-z ]{2,20})", re.IGNORECASE),
}

# Kata kunci catatan/temuan risiko
_NOTE_HINTS = ("syarat khusus", "catatan", "rekomendasi", "kesimpulan",
               "proteksi", "kebakaran", "risiko", "hydrant", "apar")

# Material mudah terbakar -> menaikkan kelas konstruksi (3 = paling rawan)
_COMBUSTIBLE = ("kayu", "wood", "spandek", "seng", "asbes", "triplek", "plywood",
                "bilik", "bambu")
_NONCOMBUSTIBLE = ("beton", "concrete", "bata", "batu", "baja", "steel", "dak beton",
                   "keramik", "ubin", "genteng")


@dataclasses.dataclass
class RiskEntities:
    okupasi_teks: str | None = None
    jenis_konstruksi: dict | None = None        # {lantai,dinding,atap,kerangka}
    kelas_konstruksi: int | None = None         # 1/2/3 (heuristik)
    nilai_pertanggungan: int | None = None
    catatan_surveyor: list[str] = dataclasses.field(default_factory=list)


def _parse_money(raw: str) -> int | None:
    digits = re.sub(r"[^\d]", "", raw)
    return int(digits) if digits else None


def _extract_okupasi(text: str) -> str | None:
    for pat in _OKUPASI_PATTERNS:
        m = pat.search(text)
        if m:
            val = m.group(1).strip()
            # Potong di akhir baris / setelah label berikutnya
            val = re.split(r"\s{2,}|No\.|Telepon|Alamat", val)[0].strip(" :.-")
            if 2 <= len(val) <= 120:
                return val
    return None


def _extract_construction(text: str) -> tuple[dict | None, int | None]:
    found: dict[str, str] = {}
    for key, pat in _MATERIAL_PATTERNS.items():
        m = pat.search(text)
        if m:
            val = m.group(1).strip().strip(".:- ").upper()
            if val and not val.lower().startswith(("efektif", "bangunan")):
                found[key] = val
    if not found:
        return None, None

    blob = " ".join(found.values()).lower()
    has_comb = any(w in blob for w in _COMBUSTIBLE)
    has_noncomb = any(w in blob for w in _NONCOMBUSTIBLE)
    if has_comb and has_noncomb:
        kelas = 2
    elif has_comb:
        kelas = 3
    elif has_noncomb:
        kelas = 1
    else:
        kelas = None
    return found, kelas


def _extract_nilai(text: str) -> int | None:
    """Ambil nilai pertanggungan terbesar (umumnya = TOTAL/harga bangunan)."""
    values = [_parse_money(m.group(1)) for m in _MONEY.finditer(text)]
    values = [v for v in values if v and v >= 1_000_000]   # buang angka kecil/noise
    return max(values) if values else None


def _extract_notes(text: str) -> list[str]:
    notes: list[str] = []
    for ln in text.split("\n"):
        low = ln.lower().strip()
        if len(low) < 8:
            continue
        if any(h in low for h in _NOTE_HINTS):
            clean = ln.strip()
            if clean not in notes:
                notes.append(clean)
    return notes[:15]


def extract_entities(cleaned_text: str, case_id: str = "") -> RiskEntities:
    ent = RiskEntities()
    ent.okupasi_teks = _extract_okupasi(cleaned_text)
    ent.jenis_konstruksi, ent.kelas_konstruksi = _extract_construction(cleaned_text)
    ent.nilai_pertanggungan = _extract_nilai(cleaned_text)
    ent.catatan_surveyor = _extract_notes(cleaned_text)
    log.info("  entitas '%s': okupasi=%r, kelas_konstruksi=%s, nilai=%s, %d catatan",
             case_id, ent.okupasi_teks, ent.kelas_konstruksi,
             ent.nilai_pertanggungan, len(ent.catatan_surveyor))
    return ent
