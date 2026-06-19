#!/usr/bin/env python3
"""
fusion/infer.py
===============
INFERENSI risk classifier terlatih untuk SEMUA kasus:
  - hitung probabilitas kelas (low/medium/high) + risk vector,
  - turunkan ATRIBUT VISUAL (transparan, dari probabilitas classifier):
      damage_severity_score        = p(high)
      structural_vulnerability_idx = 0.5*p(medium) + 1.0*p(high)
      damage_level                 = moderate bila severity>=0.5, selain itu minor
      risk_visual                  = kelas prediksi
    (Catatan: atribut ini DITURUNKAN, bukan dilatih terpisah, karena tidak ada
     label ground-truth atribut — didokumentasikan demikian di tesis.)
  - simpan risk vector (.npy), tulis blok risk_classification ke output/cases,
    dan (--to-db) simpan ke tabel risk_classification + visual_attributes.

Butuh torch. Jalankan:
    python fusion/infer.py --output output --split all --to-db
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    _pkg = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_pkg.parent))
    __package__ = _pkg.name + ".fusion"

import numpy as np
import torch

from .data import build_dataset, IDX2LABEL
from .model import TriModalFusion

MODEL_VERSION = "fusion-crossattn-v1"


def main() -> None:
    ap = argparse.ArgumentParser(description="Inferensi risk classifier -> DB + risk vector.")
    ap.add_argument("--output", default="output")
    ap.add_argument("--model", default="fusion/risk_model.pt")
    ap.add_argument("--split", default="all", choices=["all", "train", "test"])
    ap.add_argument("--to-db", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output).expanduser().resolve()
    ckpt = torch.load(args.model, map_location="cpu")
    cfg = ckpt["config"]
    model = TriModalFusion(cfg["text_dim"], cfg["visual_dim"], cfg["occ_dim"],
                           d=cfg["d"], dropout=cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    ds = build_dataset(out_dir, args.split, require_label=False)
    if ds["n"] == 0:
        raise SystemExit("Tidak ada kasus untuk diinferensi.")

    store = conn = None
    if args.to_db:
        from ..db import mysql_store
        store = mysql_store
        conn = mysql_store.connect(create_db=False)
        mysql_store.init_schema(conn)

    vec_dir = out_dir / "risk_vectors"; vec_dir.mkdir(parents=True, exist_ok=True)
    t = torch.from_numpy(ds["text"]); v = torch.from_numpy(ds["visual"]); o = torch.from_numpy(ds["occ"])
    with torch.no_grad():
        logits, rvec, _ = model(t, v, o, return_vector=True)
        probs = torch.softmax(logits, dim=1).numpy()
        rvec = rvec.numpy()

    n = 0
    try:
        for i, cid in enumerate(ds["ids"]):
            p = {"low": float(probs[i, 0]), "medium": float(probs[i, 1]), "high": float(probs[i, 2])}
            pred = IDX2LABEL[int(probs[i].argmax())]
            vpath = vec_dir / f"{cid}.npy"; np.save(vpath, rvec[i].astype(np.float32))
            severity = p["high"]
            vulnerability = 0.5 * p["medium"] + 1.0 * p["high"]
            damage_level = "moderate" if severity >= 0.5 else "minor"

            # tulis balik ke output/cases (agar clause selection bisa pakai prediksi)
            cpath = out_dir / "cases" / f"{cid}.json"
            if cpath.exists():
                rec = json.loads(cpath.read_text(encoding="utf-8"))
                rec["risk_classification"] = {
                    "kelas_risiko": pred, "prob_low": p["low"], "prob_medium": p["medium"],
                    "prob_high": p["high"], "risk_vector_path": str(vpath),
                    "model_version": MODEL_VERSION}
                rec["visual_attributes"] = {
                    "structural_vulnerability_index": round(vulnerability, 4),
                    "damage_severity_score": round(severity, 4),
                    "damage_level": damage_level, "risk_visual": pred,
                    "model_version": MODEL_VERSION}
                cpath.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

            if conn is not None:
                store.save_risk_classification(conn, cid, pred, p, str(vpath), MODEL_VERSION)
                store.save_visual_attributes(conn, cid, round(vulnerability, 4),
                                             round(severity, 4), damage_level, pred, p, MODEL_VERSION)
            n += 1
            print(f"  {cid}: {pred} (low={p['low']:.2f} med={p['medium']:.2f} high={p['high']:.2f})"
                  + (" -> DB" if conn else ""))
    finally:
        if conn is not None:
            conn.close()
    print(f"\nSelesai inferensi {n} kasus"
          + (" -> risk_classification + visual_attributes + risk_vectors/*.npy." if args.to_db
             else " -> risk_vectors/*.npy + blok di output/cases."))


if __name__ == "__main__":
    main()
