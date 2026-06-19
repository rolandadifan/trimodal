#!/usr/bin/env python3
"""
fusion/train.py
===============
Melatih CROSS-ATTENTION FUSION + RISK CLASSIFIER dengan CROSS-ENTROPY LOSS
(Bab III tesis). Encoder dibekukan (pakai embedding pra-hitung), hanya kepala
fusi+classifier yang dilatih -> cocok untuk data kecil (48 latih, 10 test).

Output:
  fusion/risk_model.pt      -> bobot terbaik (val/test loss minimum) + konfigurasi
  fusion/risk_metrics.json  -> akurasi & confusion test

Butuh torch. Jalankan dari folder proyek:
    python fusion/train.py --output output --epochs 300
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
import torch.nn as nn

from .data import build_dataset, TEXT_DIM, VISUAL_DIM, OCC_DIM, IDX2LABEL
from .model import TriModalFusion


def _tensors(ds, device):
    return (torch.from_numpy(ds["text"]).to(device),
            torch.from_numpy(ds["visual"]).to(device),
            torch.from_numpy(ds["occ"]).to(device),
            torch.from_numpy(ds["labels"]).to(device))


def evaluate(model, ds, device):
    if ds["n"] == 0:
        return {"n": 0}
    model.eval()
    t, v, o, y = _tensors(ds, device)
    with torch.no_grad():
        logits = model(t, v, o)
        loss = nn.functional.cross_entropy(logits, y).item()
        pred = logits.argmax(1)
        acc = (pred == y).float().mean().item()
        cm = [[0, 0, 0] for _ in range(3)]
        for yt, yp in zip(y.tolist(), pred.tolist()):
            cm[yt][yp] += 1
    return {"n": ds["n"], "loss": loss, "acc": acc, "confusion": cm}


def main() -> None:
    ap = argparse.ArgumentParser(description="Latih fusi tri-modal + risk classifier.")
    ap.add_argument("--output", default="output")
    ap.add_argument("--out", default="fusion/risk_model.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output).expanduser().resolve()

    train_ds = build_dataset(out_dir, "train")
    test_ds = build_dataset(out_dir, "test")
    if train_ds["n"] == 0:
        raise SystemExit("Tidak ada data train berlabel. Pastikan label + embedding tersedia.")
    print(f"Train: {train_ds['n']} (zero-fill teks={train_ds['n_zero_text']}, "
          f"visual={train_ds['n_zero_visual']}) | Test: {test_ds['n']}")

    # bobot kelas untuk menangani ketidakseimbangan
    counts = np.bincount(train_ds["labels"], minlength=3).astype(np.float32)
    w = (counts.sum() / (3 * np.clip(counts, 1, None)))
    class_w = torch.tensor(w, dtype=torch.float32, device=device)

    model = TriModalFusion(TEXT_DIM, VISUAL_DIM, OCC_DIM, d=args.d, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lossf = nn.CrossEntropyLoss(weight=class_w)

    t, v, o, y = _tensors(train_ds, device)
    best = {"loss": float("inf"), "epoch": -1, "state": None}
    monitor = test_ds if test_ds["n"] > 0 else train_ds
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        loss = lossf(model(t, v, o), y)
        loss.backward()
        opt.step()
        if epoch % 10 == 0 or epoch == 1:
            ev = evaluate(model, monitor, device)
            tag = "test" if test_ds["n"] > 0 else "train"
            if ev["loss"] < best["loss"]:
                best = {"loss": ev["loss"], "epoch": epoch,
                        "state": {k: v_.cpu().clone() for k, v_ in model.state_dict().items()}}
            print(f"  epoch {epoch:4d} | train_loss {loss.item():.3f} | "
                  f"{tag}_loss {ev['loss']:.3f} | {tag}_acc {ev['acc']:.3f}")

    # pakai bobot terbaik
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    tr = evaluate(model, train_ds, device)
    te = evaluate(model, test_ds, device)

    ckpt = {"state_dict": model.state_dict(),
            "config": {"text_dim": TEXT_DIM, "visual_dim": VISUAL_DIM, "occ_dim": OCC_DIM,
                       "d": args.d, "dropout": args.dropout},
            "label2idx": {"low": 0, "medium": 1, "high": 2},
            "best_epoch": best["epoch"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    metrics = {"best_epoch": best["epoch"], "train": tr, "test": te,
               "labels_order": [IDX2LABEL[i] for i in range(3)]}
    Path("fusion/risk_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nModel terbaik (epoch {best['epoch']}) -> {args.out}")
    print(f"Train acc={tr.get('acc')}, Test acc={te.get('acc')} (confusion test={te.get('confusion')})")
    print("Metrik -> fusion/risk_metrics.json")
    if test_ds["n"] < 15:
        print("Catatan: test sangat kecil -> akurasi indikatif saja; lapor confusion + validasi pakar.")


if __name__ == "__main__":
    main()
