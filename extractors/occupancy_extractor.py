"""
extractors/occupancy_extractor.py
=================================
MODALITAS OKUPASI.

Bertugas TUNGGAL: mengubah deskripsi okupasi sebuah kasus (mis. "KANTOR, GUDANG
DAN PENGINAPAN KARYAWAN" atau "LPG Plant") menjadi fitur okupasi terstruktur,
dengan mencocokkannya ke kode okupasi pada REFERENSI okupasi.pdf.

Seluruh konteks okupasi mengacu pada okupasi.pdf (via OccupancyReference).
Keluaran utama: kode okupasi terpilih + tarif premi per kelas konstruksi, yang
berperan sebagai "modifier risiko" dalam vektor risiko (lihat Bab III tesis).
"""

from __future__ import annotations

import dataclasses
import re

from rapidfuzz import fuzz, process

from .. import config
from ..utils.logging_conf import get_logger
from .okupasi_reference import OccupancyCode, OccupancyReference

log = get_logger(__name__)

# Ekspansi istilah ID -> EN agar cocok dengan keterangan okupasi.pdf (mayoritas EN).
# Kunci dict ini juga dipakai sebagai LEKSIKON untuk menyaring kata kunci jenis
# bangunan dari teks dokumen / nama kasus (fallback bila label okupasi tak ada).
_KEYWORD_MAP = {
    "gudang": "warehouse storage",
    "warehouse": "warehouse storage",
    "kantor": "office private building",
    "gedung": "office building private",
    "office": "office private building",
    "pabrik": "factory manufacture",
    "manufaktur": "factory manufacture",
    "rumah": "dwelling house private building",
    "ruko": "shop house dwelling store",
    "apartemen": "apartment condominium",
    "apartment": "apartment condominium",
    "kondominium": "apartment condominium",
    "hotel": "hotel motel inn",
    "motel": "hotel motel inn",
    "penginapan": "inn lodging hotel",
    "pasar": "market shopping store",
    "mall": "shopping mall center store",
    "perbelanjaan": "shopping mall center store",
    "toko": "shop store",
    "gas": "gas liquefied",
    "lpg": "liquefied gas petroleum",
    "elpiji": "liquefied gas petroleum lpg",
    "plastik": "plastic articles",
    "plasindo": "plastic articles manufacture",
    "kimia": "chemical products",
    "bahan kimia": "chemical products",
    "listrik": "power station electric",
    "pembangkit": "power station electric",
    "pltu": "power station steam",
    "pltgu": "power station combined cycle",
    "mesin": "machinery industrial",
    "bengkel": "repair shop workshop motor vehicle",
    "sekolah": "school university",
    "universitas": "school university college",
    "kampus": "school university college",
    "rumah sakit": "hospital sanatorium caring",
    "klinik": "hospital sanatorium clinic",
    "restoran": "restaurant eating drinking",
    "rumah makan": "restaurant eating drinking",
    "wahana": "recreation sport entertainment",
    "kolam": "swimming pool recreation",
    "renang": "swimming pool recreation",
    "waterpark": "swimming pool waterpark recreation",
    "spbu": "petrol diesel fuel station",
    "tower": "telecommunication transmission tower broadcasting",
    "menara": "telecommunication transmission tower broadcasting",
    "telekomunikasi": "telecommunication transmission tower operator",
    "vsat": "telecommunication transmission tower satellite",
    "bts": "telecommunication transmission tower",
    "finansial": "office private building",
    "data center": "data center telecommunication",
}

_STOP = {"dan", "atau", "the", "of", "and", "or", "pt", "untuk", "dengan", "di"}


@dataclasses.dataclass
class OccupancyCandidate:
    kode: str
    keterangan: str
    score: float                     # skor fuzzy token_set_ratio (0-100)
    keyword_overlap: float = 0.0     # rasio kata-kunci jenis bangunan yang cocok (0-1)
    rerank_score: float = 0.0        # skor gabungan fuzzy + overlap (dasar pemeringkatan)


@dataclasses.dataclass
class CaseOccupancy:
    case_id: str
    query: str                       # teks okupasi yang dipakai untuk match
    kelas_konstruksi: int            # 1/2/3 (dideteksi atau default)
    query_source: str = "none"       # asal query: label | text | nama_kasus | none
    matched_kode: str | None = None
    matched_keterangan: str | None = None
    score: float = 0.0               # skor fuzzy kandidat terpilih
    rerank_score: float = 0.0        # skor gabungan (fuzzy+overlap) kandidat terpilih
    tarif_bawah: float | None = None  # tarif (‰) sesuai kelas konstruksi
    tarif_atas: float | None = None
    candidates: list[OccupancyCandidate] = dataclasses.field(default_factory=list)
    matched: bool = False


class OccupancyExtractor:
    def __init__(self, reference: OccupancyReference,
                 cfg: config.OccupancyConfig | None = None):
        self.ref = reference
        self.cfg = cfg or config.OccupancyConfig()
        self._rated = self.ref.rated_codes
        # Teks pencarian tiap kode = keterangan SENDIRI + keterangan INDUK-nya.
        # Banyak sub-kode bertarif tidak mengulang kata kategori (mis. kode hotel
        # 29411 = "certified below 3 star"; kata "hotel" ada di induk 2941), maka
        # keterangan induk (berdasarkan prefix kode) digabungkan agar match akurat.
        self._choices: dict[str, str] = {}
        for c in self._rated:
            ancestors = [o.keterangan for o in self.ref.codes
                         if len(o.kode) < len(c.kode) and c.kode.startswith(o.kode)]
            self._choices[c.kode] = self._normalize(" ".join(ancestors + [c.keterangan]))

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        toks = []
        for t in text.split():
            if t in _STOP or len(t) <= 1:
                continue
            # stemming ringan: samakan jamak Inggris (apartments -> apartment)
            if len(t) > 3 and t.endswith("s"):
                t = t[:-1]
            toks.append(t)
        return " ".join(toks)

    def _expand_query(self, raw: str) -> str:
        norm = self._normalize(raw)
        extra = []
        low = raw.lower()
        for k, v in _KEYWORD_MAP.items():
            if re.search(r"\b" + re.escape(k) + r"\b", low):
                extra.append(v)
        return (norm + " " + " ".join(extra)).strip()

    def _anchor_tokens(self, raw: str) -> set[str]:
        """Kumpulan token 'jangkar' dari ekspansi kata-kunci jenis bangunan.

        Dipakai untuk re-ranking: kandidat kode yang keterangannya memuat token
        ini (mis. 'warehouse', 'hotel', 'apartment') diberi bobot lebih, sehingga
        kode yang relevan secara semantik naik ke atas walau skor fuzzy mirip.
        """
        low = raw.lower()
        toks: set[str] = set()
        for k, v in _KEYWORD_MAP.items():
            if re.search(r"\b" + re.escape(k) + r"\b", low):
                toks.update(self._normalize(v).split())
        return toks

    def _keywords_in(self, text: str) -> list[str]:
        """Saring kata kunci jenis bangunan yang muncul di teks (leksikon = kunci _KEYWORD_MAP)."""
        if not text:
            return []
        low = text.lower()
        found: list[str] = []
        for k in _KEYWORD_MAP:
            if re.search(r"\b" + re.escape(k) + r"\b", low) and k not in found:
                found.append(k)
        return found

    def _resolve_query(self, okupasi_text: str, fallback_text: str,
                       case_name: str) -> tuple[str, str]:
        """Tentukan teks pencarian okupasi secara bertingkat.

        Prioritas: label okupasi eksplisit -> kata kunci dari teks dokumen ->
        kata kunci dari nama kasus -> nama kasus apa adanya.
        """
        if okupasi_text and okupasi_text.strip():
            return okupasi_text.strip(), "label"
        kw = self._keywords_in(fallback_text)
        if kw:
            return " ".join(kw), "text"
        kw_name = self._keywords_in(case_name)
        if kw_name:
            return " ".join(kw_name), "nama_kasus"
        if case_name and case_name.strip():
            return case_name.strip(), "nama_kasus"
        return "", "none"

    def extract(self, case_id: str, okupasi_text: str,
                kelas_konstruksi: int | None = None,
                fallback_text: str = "", case_name: str = "") -> CaseOccupancy:
        kelas = kelas_konstruksi or self.cfg.default_kelas_konstruksi
        query_text, source = self._resolve_query(okupasi_text or "", fallback_text, case_name)
        result = CaseOccupancy(case_id=case_id, query=query_text,
                               kelas_konstruksi=kelas, query_source=source)
        if not query_text:
            log.warning("  kasus '%s' tanpa teks okupasi maupun kata kunci -> tidak bisa match",
                        case_id)
            return result

        query = self._expand_query(query_text)
        anchors = self._anchor_tokens(query_text)

        # Ambil kolam kandidat lebih besar dulu, lalu re-rank dengan overlap kata-kunci.
        pool = process.extract(
            query, self._choices,
            scorer=fuzz.token_set_ratio,
            limit=max(15, self.cfg.top_k_candidates * 3),
        )
        # pool: list[(keterangan_norm, score, kode)]
        cand: list[OccupancyCandidate] = []
        for choice_norm, score, kode in pool:
            code = self.ref.get(kode)
            # overlap = berapa banyak token jangkar muncul di keterangan kode
            if anchors:
                ctoks = set(choice_norm.split())
                overlap = len(anchors & ctoks) / len(anchors)
            else:
                overlap = 0.0
            rerank = 0.6 * float(score) + overlap * self.cfg.rerank_keyword_weight
            cand.append(OccupancyCandidate(
                kode=kode, keterangan=code.keterangan, score=float(score),
                keyword_overlap=round(overlap, 3), rerank_score=round(rerank, 2),
            ))

        # Urutkan ulang berdasarkan skor gabungan, simpan top_k teratas.
        cand.sort(key=lambda c: c.rerank_score, reverse=True)
        result.candidates = cand[: self.cfg.top_k_candidates]

        # Ambang penerimaan SADAR-SUMBER: query dari nama kasus paling tak tepercaya.
        threshold = (self.cfg.min_score_name_only if source == "nama_kasus"
                     else self.cfg.min_match_score)
        best = result.candidates[0] if result.candidates else None
        # Diterima bila skor gabungan >= ambang. Untuk nama_kasus tanpa overlap
        # kata-kunci sama sekali, butuh skor fuzzy sangat tinggi (>=85) agar diterima.
        accept = bool(best) and best.rerank_score >= threshold
        if (best and source == "nama_kasus" and best.keyword_overlap == 0.0
                and best.score < 85.0):
            accept = False

        if accept:
            code = self.ref.get(best.kode)
            tarif = code.tarif_kelas(kelas) or code.tarif_kelas(1)
            result.matched = True
            result.matched_kode = best.kode
            result.matched_keterangan = best.keterangan
            result.score = best.score
            result.rerank_score = best.rerank_score
            if tarif:
                result.tarif_bawah, result.tarif_atas = tarif
            log.info("  kasus '%s' okupasi -> %s '%s' (fuzzy %.0f, gabungan %.0f, overlap %.0f%%, "
                     "sumber=%s, K%d, tarif %s-%s)",
                     case_id, best.kode, best.keterangan[:38], best.score, best.rerank_score,
                     best.keyword_overlap * 100, source, kelas,
                     result.tarif_bawah, result.tarif_atas)
        else:
            top = best.rerank_score if best else 0
            log.warning("  kasus '%s' okupasi tak match meyakinkan (sumber=%s, skor gabungan tertinggi %.0f "
                        "< ambang %.0f) -> perlu verifikasi manual",
                        case_id, source, top, threshold)
        return result