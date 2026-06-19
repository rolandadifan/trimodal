#!/usr/bin/env bash
# =====================================================================
# run_all.sh  --  Jalankan SELURUH pipeline tesis Tri-Modal Fusion
# dari ekstraksi data hingga fine-tuning LoRA & generasi klausul,
# dengan SEMUA hasil tersimpan otomatis ke database (TO_DB=1).
#
# Pakai:
#   chmod +x run_all.sh
#   ./run_all.sh                 # semua tahap berurutan
#   SKIP_FINETUNE=1 ./run_all.sh # lewati STAGE 4-5 (LoRA) bila belum mau
#
# Kredensial DB dibaca dari db.env. Butuh: torch, transformers, timm, pymysql,
# mlx-lm (untuk fine-tuning di Apple Silicon), python-docx.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"
[ -f db.env ] && { set -a; . ./db.env; set +a; }
PY="${PY:-python}"

banner() { echo ""; echo "============================================================"; echo ">>> $1"; echo "============================================================"; }

banner "STAGE 0 — Cek dependensi"
$PY - <<'P'
import importlib.util as u
need=["torch","transformers","timm","pymysql","docx"]
miss=[m for m in need if u.find_spec(m) is None]
print("  Terpasang:", "SEMUA OK" if not miss else "KURANG -> "+", ".join(miss))
if miss: print("  Pasang dulu: pip install torch transformers timm pymysql python-docx mlx-lm pyyaml")
P

banner "STAGE 1 — Uji koneksi MySQL"
./run_pipeline.sh dbtest

banner "STAGE 2 — Ekstraksi + Embedding + Split + Clause Selection + Train Instruction (-> DB)"
# Mengunduh bobot IndoBERT & ViT saat pertama (perlu internet). Semua live ke DB.
EMBED_TEXT=1 EMBED_IMAGE=1 TO_DB=1 ./run_pipeline.sh

banner "STAGE 3 — Fusion (cross-attention) + Risk Classifier (cross-entropy) -> DB"
./run_pipeline.sh train-risk           # latih: fusion/risk_model.pt + fusion/risk_metrics.json
TO_DB=1 ./run_pipeline.sh infer-risk   # prediksi -> risk_classification + visual_attributes

if [ "${SKIP_FINETUNE:-0}" != "1" ]; then
  banner "STAGE 4 — Fine-Tuning LoRA (generator klausul)"
  mlx_lm.lora --config finetune/lora_config.yaml

  banner "STAGE 5 — Generasi klausul (LLM+LoRA) -> DB + Word"
  TO_DB=1 $PY finetune/generate_clauses.py --split test --to-db \
      --model finetune/base-qwen-4bit --adapter finetune/adapters \
      --docx-dir output/generated_docx
else
  echo "(STAGE 4-5 fine-tuning DILEWATI karena SKIP_FINETUNE=1)"
fi

banner "SELESAI"
echo "Lihat hasil di database:  mysql -h ${MYSQL_HOST:-127.0.0.1} -u ${MYSQL_USER:-root} -p ${MYSQL_DB:-trimodal} < verify.sql"
