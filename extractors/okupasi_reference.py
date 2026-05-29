"""
extractors/okupasi_reference.py
===============================
Parser REFERENSI okupasi (SEOJK No.6/SEOJK.05/2017) dari file okupasi.pdf.

Modul ini adalah SATU-SATUNYA sumber kebenaran untuk konteks okupasi (lihat
ketentuan tesis): seluruh kode okupasi, keterangan, dan tarif premi per Kelas
Konstruksi diambil dari okupasi.pdf, bukan dari hardcode.

Struktur tabel okupasi.pdf (Tabel I.A) per baris:
    <kode 2-6 digit>  <keterangan multi-baris>  <0/2/6 angka tarif (per-mil)>
Angka tarif memakai format desimal Indonesia (koma), urutan kolom:
    [K1 bawah, K1 atas, K2 bawah, K2 atas, K3 bawah, K3 atas]
Baris berjudul tanpa tarif ditandai "Judul tanpa tarif".
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import fitz  # PyMuPDF

from ..utils.logging_conf import get_logger

log = get_logger(__name__)

_CODE = re.compile(r"^\d{2,6}$")
_NUM = re.compile(r"^\d+,\d+$")
_HEADER_HINTS = ("Kode", "Okupasi", "Tarif", "Keterangan", "Kelas", "TARIF", "- ")


@dataclasses.dataclass
class OccupancyCode:
    kode: str
    keterangan: str
    # tarif per Kelas Konstruksi: masing-masing (bawah, atas) per-mil (‰); None bila judul
    k1: tuple[float, float] | None = None
    k2: tuple[float, float] | None = None
    k3: tuple[float, float] | None = None

    @property
    def is_heading(self) -> bool:
        return self.k1 is None and self.k2 is None and self.k3 is None

    def tarif_kelas(self, kelas: int) -> tuple[float, float] | None:
        return {1: self.k1, 2: self.k2, 3: self.k3}.get(kelas)


class OccupancyReference:
    """Lookup kode okupasi hasil parsing okupasi.pdf."""

    def __init__(self, codes: list[OccupancyCode]):
        self.codes = codes
        self._by_kode = {c.kode: c for c in codes}

    def __len__(self) -> int:
        return len(self.codes)

    def get(self, kode: str) -> OccupancyCode | None:
        return self._by_kode.get(kode)

    @property
    def rated_codes(self) -> list[OccupancyCode]:
        """Kode yang punya tarif (bukan baris judul)."""
        return [c for c in self.codes if not c.is_heading]

    # ----- Pembuatan dari PDF ----- #
    @classmethod
    def from_pdf(cls, pdf_path: Path) -> "OccupancyReference":
        if not Path(pdf_path).exists():
            raise FileNotFoundError(
                f"okupasi.pdf tidak ditemukan: {pdf_path}. "
                "File ini WAJIB ada sebagai referensi modalitas okupasi."
            )
        lines = cls._collect_table_lines(pdf_path)
        codes = cls._parse_lines(lines)
        log.info("okupasi.pdf: %d kode okupasi (%d bertarif) ter-parse dari %s",
                 len(codes), sum(1 for c in codes if not c.is_heading), Path(pdf_path).name)
        return cls(codes)

    @staticmethod
    def _collect_table_lines(pdf_path: Path) -> list[str]:
        """Ambil baris teks Tabel I.A; berhenti sebelum Tabel I.B (Loss Limit)."""
        doc = fitz.open(pdf_path)
        lines: list[str] = []
        for page in doc:
            t = page.get_text()
            if "TABEL I.B" in t or "POLIS LOSS LIMIT" in t:
                t = t.split("TABEL I.B")[0]
                lines += [ln.strip() for ln in t.splitlines() if ln.strip()]
                break
            lines += [ln.strip() for ln in t.splitlines() if ln.strip()]
        doc.close()
        return lines

    @staticmethod
    def _parse_lines(lines: list[str]) -> list[OccupancyCode]:
        entries: list[dict] = []
        cur: dict | None = None

        def flush(c: dict | None) -> None:
            if c and (c["tarif"] or c["heading"]):
                entries.append(c)

        for ln in lines:
            if _CODE.match(ln):
                flush(cur)
                cur = {"kode": ln, "ket": [], "tarif": [], "heading": False}
            elif cur is not None:
                if _NUM.match(ln):
                    cur["tarif"].append(float(ln.replace(",", ".")))
                elif ln.lower().startswith("judul tanpa tarif"):
                    cur["heading"] = True
                elif not any(h in ln for h in _HEADER_HINTS):
                    if not cur["tarif"]:               # keterangan datang sebelum tarif
                        cur["ket"].append(ln)
        flush(cur)

        out: list[OccupancyCode] = []
        for e in entries:
            t = e["tarif"]
            k1 = (t[0], t[1]) if len(t) >= 2 else None
            k2 = (t[2], t[3]) if len(t) >= 4 else None
            k3 = (t[4], t[5]) if len(t) >= 6 else None
            out.append(OccupancyCode(
                kode=e["kode"],
                keterangan=" ".join(e["ket"]).strip(),
                k1=k1, k2=k2, k3=k3,
            ))
        return out
