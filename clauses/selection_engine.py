"""
clauses/selection_engine.py
===========================
MESIN PEMILIHAN KLAUSUL berbasis ATURAN (rule-based), sesuai Bab III tesis:
"sebelum generasi teks oleh LLM, sistem memetakan atribut risiko ke komponen
klausul yang relevan ... contoh: okupasi risiko tinggi -> deductible & subjectivity
ditingkatkan". Pendekatan ini memastikan klausul berbasis PARAMETER RISIKO, bukan
sekadar generasi bebas.

LOGIKA KEPUTUSAN (deterministik):
  1. base_clauses        : klausul standar yang selalu disertakan.
  2. by_risk[kelas]      : deductible + subjectivity + extensions + exclusions
                           bertingkat menurut low/medium/high.
  3. by_okupasi_keyword  : tambahan komponen sesuai jenis okupasi (gudang, dapur,
                           hotel, gas/kimia, bank/kantor, tower) -- dicocokkan dari
                           teks/keterangan okupasi.
  4. high_value          : bila nilai pertanggungan >= ambang, tambah klausul nilai.

Input  : profil risiko (kelas_risiko, okupasi_text, okupasi_keterangan,
         nilai_pertanggungan, kelas_konstruksi).
Output : ClauseSelection (deductible, subjectivity[], extensions[], exclusions[],
         base_clauses[], summary) -> disimpan ke output/cases + tabel clause_selection.

Aturan dimuat dari clauses/rules.json (boleh disesuaikan tim BEQA tanpa ubah kode).
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "rules.json"


@dataclasses.dataclass
class ClauseSelection:
    case_id: str
    kelas_risiko: str
    risk_source: str
    deductible: str
    subjectivity: list[str]
    extensions: list[str]
    exclusions: list[str]
    base_clauses: list[str]
    rule_version: str
    matched_okupasi_rules: list[str] = dataclasses.field(default_factory=list)

    def summary_text(self) -> str:
        parts = [f"Deductible: {self.deductible}"]
        if self.subjectivity:
            parts.append("Subjectivity:\n  - " + "\n  - ".join(self.subjectivity))
        if self.extensions:
            parts.append("Perluasan jaminan:\n  - " + "\n  - ".join(self.extensions))
        if self.exclusions:
            parts.append("Pengecualian:\n  - " + "\n  - ".join(self.exclusions))
        parts.append("Klausul standar:\n  - " + "\n  - ".join(self.base_clauses))
        return "\n\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "kelas_risiko": self.kelas_risiko,
            "risk_source": self.risk_source,
            "deductible": self.deductible,
            "subjectivity": self.subjectivity,
            "extensions": self.extensions,
            "exclusions": self.exclusions,
            "base_clauses": self.base_clauses,
            "matched_okupasi_rules": self.matched_okupasi_rules,
            "rule_version": self.rule_version,
            "summary": self.summary_text(),
        }


class ClauseSelectionEngine:
    def __init__(self, rules_path: Path = RULES_PATH):
        self.rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))

    @staticmethod
    def _dedup(seq):
        out = []
        for x in seq:
            if x and x not in out:
                out.append(x)
        return out

    def select(self, case_id: str, kelas_risiko: str, risk_source: str = "label",
               okupasi_text: str = "", okupasi_keterangan: str = "",
               nilai_pertanggungan: int | None = None,
               kelas_konstruksi: int | None = None) -> ClauseSelection:
        risk = (kelas_risiko or "").strip().lower()
        if risk not in ("low", "medium", "high"):
            risk = "medium"   # default konservatif bila risiko tak diketahui

        by_risk = self.rules["by_risk"][risk]
        subjectivity = list(by_risk.get("subjectivity", []))
        extensions = list(by_risk.get("extensions", []))
        exclusions = list(by_risk.get("exclusions", []))
        base = list(self.rules.get("base_clauses", []))
        deductible = by_risk["deductible"]["text"]

        # Aturan berbasis okupasi (cocokkan kata kunci ke teks+keterangan okupasi)
        haystack = f"{okupasi_text} {okupasi_keterangan}".lower()
        matched = []
        for pattern, comp in self.rules.get("by_okupasi_keyword", {}).items():
            if re.search(r"(" + pattern + r")", haystack):
                matched.append(pattern)
                subjectivity += comp.get("subjectivity", [])
                extensions += comp.get("extensions", [])
                exclusions += comp.get("exclusions", [])

        # Aturan nilai pertanggungan tinggi
        thr = self.rules.get("high_value_threshold_idr")
        if nilai_pertanggungan and thr and nilai_pertanggungan >= thr:
            base += self.rules.get("high_value_clauses", [])

        return ClauseSelection(
            case_id=case_id, kelas_risiko=risk, risk_source=risk_source,
            deductible=deductible,
            subjectivity=self._dedup(subjectivity),
            extensions=self._dedup(extensions),
            exclusions=self._dedup(exclusions),
            base_clauses=self._dedup(base),
            rule_version=self.rules.get("version", "1.0"),
            matched_okupasi_rules=matched,
        )

    def select_from_record(self, rec: dict) -> ClauseSelection:
        """Bangun seleksi klausul dari satu record output/cases.

        Sumber risiko: label BEQA bila ada (ground-truth); jika tidak, dari hasil
        classifier (rec['risk_classification']) bila tersedia.
        """
        label = rec.get("label", {}) or {}
        risk = (label.get("kelas_risiko") or "").strip().lower()
        src = "label"
        if risk not in ("low", "medium", "high"):
            rc = rec.get("risk_classification", {}) or {}
            risk = (rc.get("kelas_risiko") or "").strip().lower()
            src = "classifier"
        ent = (rec.get("text") or {}).get("entities", {}) or {}
        occ = rec.get("occupancy", {}) or {}
        return self.select(
            case_id=rec["case_id"], kelas_risiko=risk, risk_source=src,
            okupasi_text=ent.get("okupasi_teks") or "",
            okupasi_keterangan=occ.get("matched_keterangan") or "",
            nilai_pertanggungan=ent.get("nilai_pertanggungan"),
            kelas_konstruksi=occ.get("kelas_konstruksi"),
        )
