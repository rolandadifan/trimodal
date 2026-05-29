"""
pipeline/chunking.py
====================
Memecah teks dokumen panjang menjadi potongan (chunk) dengan tumpang tindih,
agar siap dipakai sebagai unit input pada tahap embedding/training berikutnya.

Pemotongan berbasis kata (whitespace) dengan ukuran & overlap dari ChunkConfig.
Pendekatan sederhana & deterministik; bisa diganti tokenizer transformer di
tahap lanjutan tanpa mengubah antarmuka.
"""

from __future__ import annotations

import dataclasses

from .. import config
from ..utils.logging_conf import get_logger

log = get_logger(__name__)


@dataclasses.dataclass
class TextChunk:
    chunk_id: str
    index: int
    text: str
    n_words: int


def chunk_text(text: str, case_id: str,
               cfg: config.ChunkConfig | None = None) -> list[TextChunk]:
    cfg = cfg or config.ChunkConfig()
    if not cfg.enabled or not text.strip():
        if text.strip():
            return [TextChunk(f"{case_id}_chunk0", 0, text.strip(),
                              len(text.split()))]
        return []

    words = text.split()
    size, overlap = cfg.chunk_size, cfg.chunk_overlap
    step = max(1, size - overlap)
    chunks: list[TextChunk] = []
    idx = 0
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(TextChunk(
            chunk_id=f"{case_id}_chunk{idx}",
            index=idx,
            text=" ".join(piece),
            n_words=len(piece),
        ))
        idx += 1
        if start + size >= len(words):
            break
    log.info("  chunking '%s': %d kata -> %d chunk", case_id, len(words), len(chunks))
    return chunks
