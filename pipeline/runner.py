"""
pipeline/runner.py
==================
Orkestrator tahap EKSTRAKSI. Merangkai modul-modul per modalitas dalam urutan:

    loading dokumen  -> text_extractor
    preprocessing    -> text_cleaning + entity_extraction
    ekstraksi konten -> visual_extractor, occupancy_extractor (ref okupasi.pdf)
    chunking         -> pipeline.chunking
    output siap train-> pipeline.dataset_builder

Setiap modalitas diproses oleh modulnya sendiri (terpisah) lalu disinkronkan
per case_id menjadi satu record. Tahap LoRA/fine-tuning TIDAK dijalankan di sini.
"""

from __future__ import annotations

from .. import config
from ..extractors.occupancy_extractor import OccupancyExtractor
from ..extractors.okupasi_reference import OccupancyReference
from ..extractors.text_extractor import TextExtractor
from ..extractors.visual_extractor import VisualExtractor
from ..preprocessing.entity_extraction import extract_entities
from ..preprocessing.text_cleaning import clean_for_entities
from ..utils.io import CasePaths, discover_cases, write_json, write_jsonl
from ..utils.logging_conf import get_logger
from .chunking import chunk_text
from .dataset_builder import build_record, to_instruction_example

log = get_logger(__name__)


class ExtractionPipeline:
    def __init__(self, cfg: config.PipelineConfig | None = None):
        self.cfg = cfg or config.PipelineConfig()
        self.cfg.ensure_dirs()

        # Referensi okupasi WAJIB dimuat sekali di awal (sumber konteks okupasi)
        self.occ_ref = OccupancyReference.from_pdf(self.cfg.occupancy.okupasi_pdf)

        # Instansiasi extractor per modalitas
        self.text_x = TextExtractor(self.cfg.text)
        self.visual_x = VisualExtractor(
            self.cfg.visual,
            preprocessed_root=self.cfg.output_dir / "preprocessed_foto",
        )
        self.occ_x = OccupancyExtractor(self.occ_ref, self.cfg.occupancy)

    # ----- satu kasus ----- #
    def process_case(self, case: CasePaths) -> dict:
        log.info("=== KASUS: %s ===", case.name)

        # 1) loading dokumen + 2) preprocessing teks
        ctext = self.text_x.extract_case(case.case_id, case.dokumen_dir)
        cleaned = clean_for_entities(ctext.combined_text)
        entities = extract_entities(cleaned, case.case_id)

        # 3) chunking teks
        chunks = chunk_text(cleaned, case.case_id, self.cfg.chunk)

        # 4) ekstraksi visual (paralel secara logis, diproses terpisah)
        cvisual = self.visual_x.extract_case(case.case_id, case.foto_dir)

        # 5) ekstraksi okupasi -> referensi okupasi.pdf
        #    Query bertingkat: label okupasi -> kata kunci teks dokumen -> nama kasus
        okupasi_text = entities.okupasi_teks or ""
        coccupancy = self.occ_x.extract(
            case.case_id, okupasi_text, entities.kelas_konstruksi,
            fallback_text=cleaned, case_name=case.name,
        )

        # 6) rakit record siap training
        record = build_record(
            case_id=case.case_id, name=case.name,
            text=ctext, entities=entities, chunks=chunks,
            visual=cvisual, occupancy=coccupancy,
            meta_path=case.meta_path, cfg=self.cfg,
        )
        write_json(self.cfg.output_dir / "cases" / f"{case.case_id}.json", record)
        return record

    # ----- seluruh dataset ----- #
    def run(self) -> list[dict]:
        cases = discover_cases(self.cfg.dataset_dir)
        records: list[dict] = []
        for c in cases:
            try:
                records.append(self.process_case(c))
            except Exception as exc:
                log.error("Kasus '%s' GAGAL diproses, dilewati: %s", c.name, exc)

        # dataset gabungan siap training (input ketiga modalitas + label)
        ds_path = self.cfg.output_dir / "dataset.jsonl"
        write_jsonl(ds_path, records)

        # contoh instruksi untuk LoRA (DISIAPKAN saja, belum di-train)
        examples = [ex for r in records if (ex := to_instruction_example(r))]
        if examples:
            write_jsonl(self.cfg.output_dir / "train_instruction.jsonl", examples)

        self._summary(records, ds_path)
        return records

    def _summary(self, records: list[dict], ds_path) -> None:
        total = len(records)
        complete = sum(1 for r in records if r["status"] == "complete")
        log.info("==================================================")
        log.info("SELESAI EKSTRAKSI: %d kasus | siap=%d | perlu dilengkapi=%d",
                 total, complete, total - complete)
        log.info("Dataset gabungan : %s", ds_path)
        log.info("Record per kasus : %s", self.cfg.output_dir / "cases")
        log.info("Tensor foto (ViT): %s", self.cfg.output_dir / "preprocessed_foto")
        log.info("==================================================")