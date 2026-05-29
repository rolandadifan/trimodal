"""
extractors/text_extractor.py
============================
MODALITAS TEKS.

Bertugas TUNGGAL: mengubah file PDF di folder dokumen/ sebuah kasus menjadi
teks mentah. Tidak melakukan cleaning, tidak mengekstrak entitas, tidak chunking
-- itu tugas modul preprocessing.

Strategi per halaman:
  1. Coba ambil teks native (PDF digital) lewat PyMuPDF.
  2. Bila teks native terlalu pendek (halaman hasil scan), rasterisasi halaman
     lalu OCR dengan Tesseract (bahasa Indonesia).

Hasil per dokumen mencatat metode yang dipakai (native / ocr / mixed) supaya
kualitas sumber bisa ditelusuri saat audit dataset.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import fitz  # PyMuPDF

from .. import config
from ..utils.io import list_files
from ..utils.logging_conf import get_logger

log = get_logger(__name__)


@dataclasses.dataclass
class DocumentText:
    filename: str
    path: str
    n_pages: int
    method: str           # "native" | "ocr" | "mixed"
    n_ocr_pages: int
    text: str


@dataclasses.dataclass
class CaseText:
    case_id: str
    documents: list[DocumentText]

    @property
    def combined_text(self) -> str:
        return "\n\n".join(d.text for d in self.documents)

    @property
    def n_documents(self) -> int:
        return len(self.documents)

    @property
    def source_method(self) -> str:
        methods = {d.method for d in self.documents}
        if not methods:
            return "none"
        if methods == {"native"}:
            return "native"
        if methods == {"ocr"}:
            return "ocr"
        return "mixed"


class TextExtractor:
    def __init__(self, cfg: config.TextConfig | None = None):
        self.cfg = cfg or config.TextConfig()
        self._ocr_available: bool | None = None
        if self.cfg.tessdata_prefix:
            os.environ["TESSDATA_PREFIX"] = self.cfg.tessdata_prefix

    # ----- OCR (lazy import agar pipeline jalan walau OCR tak terpasang) ----- #
    def _ensure_ocr(self) -> bool:
        if self._ocr_available is not None:
            return self._ocr_available
        try:
            import pytesseract  # noqa: F401
            from PIL import Image  # noqa: F401
            self._ocr_available = True
        except Exception as exc:  # pragma: no cover
            log.warning("OCR tidak tersedia (%s). Halaman hasil scan dilewati.", exc)
            self._ocr_available = False
        return self._ocr_available

    def _ocr_page(self, page: "fitz.Page") -> str:
        import io
        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=self.cfg.ocr_dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img, lang=self.cfg.ocr_lang)

    # ----- API utama ----- #
    def extract_document(self, pdf_path: Path) -> DocumentText:
        doc = fitz.open(pdf_path)
        parts: list[str] = []
        n_ocr = 0
        for i, page in enumerate(doc):
            native = page.get_text().strip()
            if len(native) >= self.cfg.native_text_min_chars:
                parts.append(native)
                continue
            # Halaman terindikasi hasil scan -> OCR
            if self.cfg.max_ocr_pages and n_ocr >= self.cfg.max_ocr_pages:
                log.info("  [%s] batas OCR (%d) tercapai, sisa halaman dilewati",
                         pdf_path.name, self.cfg.max_ocr_pages)
                break
            if self._ensure_ocr():
                try:
                    ocr_text = self._ocr_page(page).strip()
                except Exception as exc:
                    # Mis. data bahasa OCR ('ind') belum terpasang. Jangan
                    # mematikan seluruh proses: nonaktifkan OCR & lanjut.
                    log.warning(
                        "  OCR gagal (%s). OCR dinonaktifkan untuk sisa proses. "
                        "Pasang data bahasa Indonesia dengan 'brew install tesseract-lang', "
                        "atau letakkan ind.traineddata di folder tessdata lalu jalankan "
                        "dengan --tessdata <folder>.", exc,
                    )
                    self._ocr_available = False
                    break  # hentikan OCR untuk dokumen ini, sisanya tanpa OCR
                if ocr_text:
                    parts.append(ocr_text)
                    n_ocr += 1
        n_pages = doc.page_count
        doc.close()

        if n_ocr == 0:
            method = "native"
        elif n_ocr == len(parts):
            method = "ocr"
        else:
            method = "mixed"
        log.info("  dok '%s': %d hal, metode=%s (ocr=%d)",
                 pdf_path.name, n_pages, method, n_ocr)
        return DocumentText(
            filename=pdf_path.name,
            path=str(pdf_path),
            n_pages=n_pages,
            method=method,
            n_ocr_pages=n_ocr,
            text="\n".join(parts),
        )

    def extract_case(self, case_id: str, dokumen_dir: Path) -> CaseText:
        pdfs = list_files(dokumen_dir, config.PDF_EXT)
        docs = [self.extract_document(p) for p in pdfs]
        if not docs:
            log.warning("  kasus '%s' tidak punya dokumen PDF di %s", case_id, dokumen_dir)
        return CaseText(case_id=case_id, documents=docs)