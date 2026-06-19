"""
fusion/data.py
==============
Pemuatan fitur untuk fusi tri-modal:
  - embedding teks  : output/preprocessed_text/<case>.npy   (IndoBERT 768)
  - embedding visual: output/visual_embeddings/<case>/_case.npy (ViT 768, agregat)
  - fitur okupasi   : dirakit dari occupancy + entities (kategori + numerik, 6-dim)
  - label           : output/cases/<case>.json -> label.kelas_risiko

Modalitas yang TIDAK tersedia (mis. embedding belum dihitung) di-zero-fill agar
kasus tetap terpakai pada data kecil; jumlah yang zero-fill dilaporkan.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

LABEL2IDX = {"low": 0, "medium": 1, "high": 2}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}
TEXT_DIM = 768
VISUAL_DIM = 768
OCC_DIM = 6


def build_occ_features(rec: dict) -> np.ndarray:
    occ = rec.get("occupancy", {}) or {}
    ent = (rec.get("text") or {}).get("entities", {}) or {}
    kelas = occ.get("kelas_konstruksi") or ent.get("kelas_konstruksi")
    oh = [0.0, 0.0, 0.0]
    if kelas in (1, 2, 3):
        oh[kelas - 1] = 1.0
    matched = 1.0 if occ.get("matched") else 0.0
    tb, ta = occ.get("tarif_bawah"), occ.get("tarif_atas")
    tarif_mid = ((tb + ta) / 2.0) if (tb is not None and ta is not None) else 0.0
    tarif_norm = min(tarif_mid / 10.0, 1.0)
    nilai = ent.get("nilai_pertanggungan") or 0
    nilai_norm = min(math.log10(nilai + 1) / 12.0, 1.0)
    return np.array(oh + [matched, tarif_norm, nilai_norm], dtype=np.float32)


def _load_npy(path: Path, dim: int):
    if path.exists():
        try:
            v = np.load(path).astype(np.float32).reshape(-1)
            if v.shape[0] == dim:
                return v, True
        except Exception:
            pass
    return np.zeros(dim, dtype=np.float32), False


def load_case_features(rec: dict, output_dir: Path):
    cid = rec["case_id"]
    t, has_t = _load_npy(output_dir / "preprocessed_text" / f"{cid}.npy", TEXT_DIM)
    v, has_v = _load_npy(output_dir / "visual_embeddings" / cid / "_case.npy", VISUAL_DIM)
    o = build_occ_features(rec)
    return {"case_id": cid, "text": t, "visual": v, "occ": o,
            "has_text": has_t, "has_visual": has_v}


def load_records(output_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((output_dir / "cases").glob("*.json"))]


def split_map(output_dir: Path) -> dict:
    mp = output_dir / "dataset_split.json"
    if not mp.exists():
        return {}
    return {r["case_id"]: r["split"]
            for r in json.loads(mp.read_text(encoding="utf-8")).get("rows", [])}


def build_dataset(output_dir: Path, which: str = "train", require_label: bool = True):
    """Kembalikan dict array siap-tensor untuk split tertentu ('train'/'test'/'all')."""
    sm = split_map(output_dir)
    feats, labels, ids, n_zero_t, n_zero_v = [], [], [], 0, 0
    for rec in load_records(output_dir):
        cid = rec["case_id"]
        if which != "all" and sm.get(cid) != which:
            continue
        lab = (rec.get("label", {}) or {}).get("kelas_risiko", "")
        lab = lab.strip().lower() if lab else ""
        if require_label and lab not in LABEL2IDX:
            continue
        f = load_case_features(rec, output_dir)
        feats.append(f)
        labels.append(LABEL2IDX.get(lab, -1))
        ids.append(cid)
        n_zero_t += (not f["has_text"])
        n_zero_v += (not f["has_visual"])
    return {
        "ids": ids,
        "text": np.stack([f["text"] for f in feats]) if feats else np.zeros((0, TEXT_DIM), np.float32),
        "visual": np.stack([f["visual"] for f in feats]) if feats else np.zeros((0, VISUAL_DIM), np.float32),
        "occ": np.stack([f["occ"] for f in feats]) if feats else np.zeros((0, OCC_DIM), np.float32),
        "labels": np.array(labels, dtype=np.int64),
        "n": len(feats), "n_zero_text": n_zero_t, "n_zero_visual": n_zero_v,
    }
