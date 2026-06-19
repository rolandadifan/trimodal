#!/usr/bin/env python3
"""
finetune/make_split.py
======================
Membagi dataset menjadi DATA TRAINING (fine-tuning) dan DATA TESTING (evaluasi)
sesuai Bab III tesis (Purposive Sampling; pembagian train/test).

Karakteristik pembagian:
  * STRATIFIED + SEEDED  -> reproducible & representatif. Stratum diambil dari
    kelas risiko (label) bila ada; jika label belum diisi, dipakai proxy okupasi
    (kelas konstruksi + status match) agar proporsi okupasi tetap terjaga.
  * ANTI-LEAKAGE         -> kasus yang terdeteksi DUPLIKAT/near-duplikat
    dikelompokkan (dup_group) dan SELALU ditempatkan di sisi yang sama. Secara
    default seluruh grup duplikat dialokasikan ke TRAIN, sehingga test set bersih
    dari kembarannya.
  * JUMLAH TEST TEPAT    -> default 10 kasus test (sisanya train), dipilih dari
    kasus tunggal (non-duplikat) secara proporsional antar-stratum.

Keluaran:
  output/dataset_split.json  -> manifest lengkap (dipakai DB & build_lora_data)
  output/dataset_split.csv   -> ringkasan mudah dibaca

Stdlib + rapidfuzz (sudah ada di requirements). Jalankan dari root proyek:
    python finetune/make_split.py --output output --n-test 10 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

try:
    from rapidfuzz import fuzz
    _HAS_FUZZ = True
except Exception:  # pragma: no cover
    _HAS_FUZZ = False

# Kata yang dibuang saat menormalkan nama untuk deteksi duplikat
_NAME_STOP = {"pt", "tbk", "persero", "yayasan", "kantor", "cabang", "kc", "kcp",
              "copy", "the", "dan", "of", "and"}


# --------------------------------------------------------------------------- #
# Pemuatan record
# --------------------------------------------------------------------------- #
def load_records(output_dir: Path) -> list[dict]:
    cases_dir = output_dir / "cases"
    recs = []
    for p in sorted(cases_dir.glob("*.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return recs


# --------------------------------------------------------------------------- #
# Kriteria kelengkapan (Bab III) & stratum
# --------------------------------------------------------------------------- #
def is_eligible(rec: dict, min_foto: int = 3) -> bool:
    """Memenuhi kriteria kelengkapan: cukup foto + ada dokumen teks."""
    vis = (rec.get("visual") or {}).get("n_images", 0)
    ndoc = (rec.get("text") or {}).get("n_documents", 0)
    return vis >= min_foto and ndoc >= 1


def has_label(rec: dict) -> bool:
    lbl = rec.get("label") or {}
    return bool((lbl.get("klausul_khusus") or "").strip())


def stratum_of(rec: dict) -> str:
    """Kunci stratifikasi. Prioritas label kelas risiko; fallback proxy okupasi."""
    lbl = rec.get("label") or {}
    kr = (lbl.get("kelas_risiko") or "").strip().lower()
    if kr in ("low", "medium", "high"):
        return f"risk_{kr}"
    occ = rec.get("occupancy") or {}
    kk = occ.get("kelas_konstruksi") or "NA"
    matched = "m" if occ.get("matched") else "u"
    return f"occ_K{kk}_{matched}"


# --------------------------------------------------------------------------- #
# Deteksi grup duplikat / near-duplikat
# --------------------------------------------------------------------------- #
def _norm_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    toks = [t for t in s.split() if t not in _NAME_STOP and len(t) > 1]
    return " ".join(toks)


def detect_duplicate_groups(recs: list[dict], threshold: int = 88) -> dict[str, str]:
    """Kembalikan map case_id -> dup_group_id. Kasus unik tidak masuk map.

    Dua kasus dianggap satu grup bila nama ter-normalisasi sangat mirip
    (token_set_ratio >= threshold) atau salah satu memuat yang lain.
    """
    items = [(r["case_id"], _norm_name(r.get("nama_objek", r["case_id"]))) for r in recs]
    parent: dict[str, str] = {cid: cid for cid, _ in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(len(items)):
        ci, ni = items[i]
        for j in range(i + 1, len(items)):
            cj, nj = items[j]
            if not ni or not nj:
                continue
            if _HAS_FUZZ:
                score = fuzz.token_set_ratio(ni, nj)
            else:  # fallback kasar tanpa rapidfuzz
                sa, sb = set(ni.split()), set(nj.split())
                score = 100 * len(sa & sb) / max(1, len(sa | sb))
            contains = ni in nj or nj in ni
            if score >= threshold or contains:
                union(ci, cj)

    # bentuk grup dgn >=2 anggota
    groups: dict[str, list[str]] = {}
    for cid, _ in items:
        groups.setdefault(find(cid), []).append(cid)
    out: dict[str, str] = {}
    gi = 1
    for root, members in groups.items():
        if len(members) >= 2:
            gid = f"dup{gi:02d}"
            gi += 1
            for m in members:
                out[m] = gid
    return out


# --------------------------------------------------------------------------- #
# Pembagian stratified seeded (jumlah test tepat, grup duplikat -> train)
# --------------------------------------------------------------------------- #
def _largest_remainder(counts: dict[str, int], total_pick: int) -> dict[str, int]:
    """Alokasi kuota per-stratum proporsional (metode sisa terbesar)."""
    grand = sum(counts.values())
    if grand == 0:
        return {k: 0 for k in counts}
    raw = {k: v / grand * total_pick for k, v in counts.items()}
    base = {k: int(v) for k, v in raw.items()}
    rem = total_pick - sum(base.values())
    order = sorted(counts, key=lambda k: (raw[k] - base[k]), reverse=True)
    for k in order[:rem]:
        base[k] += 1
    return base


def make_split(recs: list[dict], n_test: int, seed: int,
               min_foto: int = 3) -> dict:
    import random
    rng = random.Random(seed)

    dup_map = detect_duplicate_groups(recs)
    by_id = {r["case_id"]: r for r in recs}

    # Kasus tunggal (non-duplikat) yang ELIGIBLE -> kolam kandidat test.
    singles_by_stratum: dict[str, list[str]] = {}
    for r in recs:
        cid = r["case_id"]
        if cid in dup_map:
            continue                      # duplikat -> selalu train
        if not is_eligible(r, min_foto):
            continue                      # kurang lengkap -> jangan jadi test
        singles_by_stratum.setdefault(stratum_of(r), []).append(cid)

    for s in singles_by_stratum:
        singles_by_stratum[s].sort()
        rng.shuffle(singles_by_stratum[s])

    counts = {s: len(v) for s, v in singles_by_stratum.items()}
    n_pool = sum(counts.values())
    n_test = min(n_test, n_pool)
    quota = _largest_remainder(counts, n_test)

    test_ids: set[str] = set()
    for s, q in quota.items():
        test_ids.update(singles_by_stratum[s][:q])
    # koreksi bila kurang/lebih akibat pembulatan stratum kosong
    if len(test_ids) < n_test:
        leftovers = [c for s in singles_by_stratum for c in singles_by_stratum[s]
                     if c not in test_ids]
        rng.shuffle(leftovers)
        for c in leftovers[: n_test - len(test_ids)]:
            test_ids.add(c)

    total = len(recs)
    ratio_test = round(n_test / total, 3) if total else 0.0
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows = []
    for r in recs:
        cid = r["case_id"]
        split = "test" if cid in test_ids else "train"
        rows.append({
            "case_id": cid,
            "nama_objek": r.get("nama_objek", cid),
            "split": split,
            "stratum": stratum_of(r),
            "dup_group": dup_map.get(cid),
            "is_eligible": is_eligible(r, min_foto),
            "has_label": has_label(r),
        })
    rows.sort(key=lambda x: (x["split"] != "test", x["case_id"]))

    return {
        "method": "stratified_seeded",
        "seed": seed,
        "n_total": total,
        "n_train": sum(1 for r in rows if r["split"] == "train"),
        "n_test": sum(1 for r in rows if r["split"] == "test"),
        "ratio_test": ratio_test,
        "min_foto": min_foto,
        "n_duplicate_groups": len(set(dup_map.values())),
        "duplicate_cases": sorted(dup_map.keys()),
        "generated_at": ts,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Tulis manifest
# --------------------------------------------------------------------------- #
def write_manifest(manifest: dict, output_dir: Path) -> tuple[Path, Path]:
    jpath = output_dir / "dataset_split.json"
    cpath = output_dir / "dataset_split.csv"
    jpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    with cpath.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "nama_objek", "split", "stratum",
                    "dup_group", "is_eligible", "has_label"])
        for r in manifest["rows"]:
            w.writerow([r["case_id"], r["nama_objek"], r["split"], r["stratum"],
                        r["dup_group"] or "", int(r["is_eligible"]), int(r["has_label"])])
    return jpath, cpath


def _refresh_existing(manifest_path: Path, recs: list[dict], min_foto: int) -> dict:
    """Pertahankan split lama; segarkan has_label/is_eligible/stratum; kasus baru -> train."""
    old = json.loads(manifest_path.read_text(encoding="utf-8"))
    prior = {r["case_id"]: r.get("split", "train") for r in old.get("rows", [])}
    prior_dup = {r["case_id"]: r.get("dup_group") for r in old.get("rows", [])}
    rows = []
    for r in recs:
        cid = r["case_id"]
        rows.append({
            "case_id": cid, "nama_objek": r.get("nama_objek", cid),
            "split": prior.get(cid, "train"),          # kasus baru -> train
            "stratum": stratum_of(r), "dup_group": prior_dup.get(cid),
            "is_eligible": is_eligible(r, min_foto), "has_label": has_label(r),
        })
    rows.sort(key=lambda x: (x["split"] != "test", x["case_id"]))
    from datetime import datetime, timezone
    out = dict(old)
    out["rows"] = rows
    out["n_total"] = len(rows)
    out["n_train"] = sum(1 for r in rows if r["split"] == "train")
    out["n_test"] = sum(1 for r in rows if r["split"] == "test")
    out["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Bagi dataset jadi train/test (stratified seeded).")
    ap.add_argument("--output", default="output", help="Folder output ekstraksi (default ./output)")
    ap.add_argument("--n-test", type=int, default=10, help="Jumlah kasus test (default 10).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-foto", type=int, default=3, help="Minimal foto agar kasus eligible.")
    ap.add_argument("--reset", action="store_true",
                    help="Paksa split BARU (acak ulang). Tanpa ini, split lama DIPERTAHANKAN "
                         "agar test set yang sudah dikunci (mis. sudah dilabeli BEQA) tidak berubah.")
    ap.add_argument("--to-db", action="store_true",
                    help="Simpan manifest split langsung ke MySQL (tabel dataset_split).")
    args = ap.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    recs = load_records(output_dir)
    if not recs:
        raise SystemExit(f"Tidak ada record di {output_dir/'cases'}. Jalankan ekstraksi dulu.")

    existing = output_dir / "dataset_split.json"
    if existing.exists() and not args.reset:
        # STABIL: pertahankan penetapan train/test lama; hanya segarkan flag &
        # tetapkan kasus BARU (yang belum ada di manifest) ke 'train'.
        manifest = _refresh_existing(existing, recs, args.min_foto)
        print("Mode: pertahankan split lama (pakai --reset untuk acak ulang).")
    else:
        manifest = make_split(recs, n_test=args.n_test, seed=args.seed, min_foto=args.min_foto)
    jpath, cpath = write_manifest(manifest, output_dir)

    if args.to_db:
        import sys as _sys
        _pkg = Path(__file__).resolve().parent.parent
        _sys.path.insert(0, str(_pkg.parent))
        from trimodal.db import mysql_store
        conn = mysql_store.connect(create_db=False)
        try:
            mysql_store.init_schema(conn)
            mysql_store.load_split(conn, jpath)
        finally:
            conn.close()

    print(f"Total kasus     : {manifest['n_total']}")
    print(f"  train         : {manifest['n_train']}")
    print(f"  test          : {manifest['n_test']}  (rasio test {manifest['ratio_test']})")
    print(f"Grup duplikat   : {manifest['n_duplicate_groups']} "
          f"({len(manifest['duplicate_cases'])} kasus -> semuanya train)")
    n_elig = sum(1 for r in manifest["rows"] if r["is_eligible"])
    n_lbl = sum(1 for r in manifest["rows"] if r["has_label"])
    print(f"Eligible (lengkap): {n_elig}/{manifest['n_total']} | berlabel BEQA: {n_lbl}")
    test_no_label = [r["case_id"] for r in manifest["rows"]
                     if r["split"] == "test" and not r["has_label"]]
    if test_no_label:
        print(f"\nPERINGATAN: {len(test_no_label)} kasus TEST belum punya label klausul BEQA.")
        print("  Label WAJIB diisi untuk evaluasi pakar (lihat finetune/prepare_labels.py).")
    print(f"\nManifest: {jpath}")
    print(f"          {cpath}")


if __name__ == "__main__":
    main()
