#!/usr/bin/env bash
# =====================================================================
# run_pipeline.sh  --  Jalankan pipeline Tri-Modal Fusion end-to-end
# =====================================================================
# Urutan: ekstraksi 3 modalitas -> pembagian train/test -> simpan ke MySQL.
# Aman dijalankan berulang (insert idempotent via ON DUPLICATE KEY UPDATE).
#
# Pakai:
#   chmod +x run_pipeline.sh          # sekali saja
#   ./run_pipeline.sh                 # jalankan semua
#   ./run_pipeline.sh extract         # hanya ekstraksi
#   ./run_pipeline.sh split           # hanya pembagian train/test
#   ./run_pipeline.sh db              # hanya muat ke MySQL
#   ./run_pipeline.sh sql             # hanya buat file insert_dataset.sql
#   EMBED_TEXT=1 ./run_pipeline.sh    # ekstraksi + embedding IndoBERT (butuh torch+transformers)
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"   # selalu berjalan dari folder proyek (trimodal/)

# --------------------------------------------------------------------- #
# KONFIGURASI -- sesuaikan dengan database Anda
# --------------------------------------------------------------------- #
# Kredensial DB dibaca dari file db.env bila ada (lebih andal daripada export
# manual tiap sesi terminal). Salin db.env.example -> db.env lalu isi.
if [ -f db.env ]; then set -a; . ./db.env; set +a; fi

export MYSQL_HOST="${MYSQL_HOST:-127.0.0.1}"
export MYSQL_PORT="${MYSQL_PORT:-3306}"
export MYSQL_USER="${MYSQL_USER:-root}"
export MYSQL_PASSWORD="${MYSQL_PASSWORD:-}"
export MYSQL_DB="${MYSQL_DB:-trimodal}"

PY="${PY:-python3}"
DATASET="dataset"
OKUPASI="dataset/okupasi.pdf"
OUTPUT="output"
N_TEST="${N_TEST:-10}"
SEED="${SEED:-42}"

step="${1:-all}"

# --------------------------------------------------------------------- #
run_extract() {
  echo ">>> [1/3] Ekstraksi (teks/dokumen, visual, okupasi) untuk semua kasus ..."
  local opts=""
  [ "${EMBED_TEXT:-0}" = "1" ] && { echo "    (mode: + embedding IndoBERT [CLS])"; opts="$opts --embed-text"; }
  [ "${EMBED_IMAGE:-0}" = "1" ] && { echo "    (mode: + embedding visual ViT)"; opts="$opts --embed-image"; }
  [ "${AUGMENT:-0}" = "1" ]    && { echo "    (mode: + augmentasi foto)"; opts="$opts --augment"; }
  [ "${TO_DB:-0}" = "1" ]      && { echo "    (mode: simpan langsung ke MySQL saat ekstraksi)"; opts="$opts --to-db"; }
  $PY main.py --dataset "$DATASET" --okupasi "$OKUPASI" --output "$OUTPUT" $opts
  echo "    Hasil: $OUTPUT/cases/*.json"
}

run_db_split() {
  echo ">>> Memuat HANYA pembagian train/test (dataset_split) ke MySQL ..."
  $PY db/mysql_store.py --split --output "$OUTPUT"
}

run_dbtest() {
  echo ">>> Uji koneksi MySQL ($MYSQL_USER@$MYSQL_HOST:$MYSQL_PORT/$MYSQL_DB, password: $([ -n "$MYSQL_PASSWORD" ] && echo YA || echo TIDAK)) ..."
  $PY - <<'PYEOF'
import os, pymysql, sys
try:
    c = pymysql.connect(host=os.getenv("MYSQL_HOST","127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT","3306")), user=os.getenv("MYSQL_USER","root"),
        password=os.getenv("MYSQL_PASSWORD",""), database=os.getenv("MYSQL_DB","trimodal"),
        charset="utf8mb4")
    with c.cursor() as cur:
        cur.execute("SELECT DATABASE(), CURRENT_USER()")
        db, who = cur.fetchone()
    print(f"   OK: tersambung ke db='{db}' sebagai {who}")
    c.close()
except Exception as e:
    print(f"   GAGAL: {e}")
    print("   -> Perbaiki kredensial di db.env (MYSQL_USER/MYSQL_PASSWORD/MYSQL_HOST).")
    sys.exit(1)
PYEOF
}

run_split() {
  echo ">>> Pembagian train/test (stratified seeded) ..."
  local opts=""
  [ "${TO_DB:-0}" = "1" ] && opts="--to-db"
  $PY finetune/make_split.py --output "$OUTPUT" --n-test "$N_TEST" --seed "$SEED" $opts
  echo "    Manifest: $OUTPUT/dataset_split.json (+ .csv)"
}

run_selection() {
  echo ">>> Mesin pemilihan klausul (rule-based) ..."
  local opts=""
  [ "${TO_DB:-0}" = "1" ] && opts="--to-db"
  $PY clauses/run_selection.py --output "$OUTPUT" $opts
}

run_lora_data() {
  echo ">>> Rakit data latih LoRA (jsonl) ..."
  $PY finetune/build_lora_data.py --output "$OUTPUT" --out finetune/data --split
}

run_instructions() {
  echo ">>> Rakit train instruction ..."
  local opts=""
  [ "${TO_DB:-0}" = "1" ] && opts="--to-db"
  $PY finetune/instructions_to_sql.py --output "$OUTPUT" --out "$OUTPUT/insert_train_instructions.sql" $opts
}

run_train_risk() {
  echo ">>> Latih Cross-Attention Fusion + Risk Classifier (cross-entropy) ..."
  $PY fusion/train.py --output "$OUTPUT" --epochs "${RISK_EPOCHS:-300}"
}

run_infer_risk() {
  echo ">>> Inferensi risk classifier -> risk vector + atribut visual ..."
  local opts=""
  [ "${TO_DB:-0}" = "1" ] && opts="--to-db"
  $PY fusion/infer.py --output "$OUTPUT" --split "${RISK_SPLIT:-all}" $opts
}

run_eval_sim() {
  echo ">>> Evaluasi kecocokan klausul (cosine similarity, data uji) -> DB ..."
  $PY eval/clause_similarity.py --output "$OUTPUT" --from "${SIM_FROM:-db}"
}

run_generate() {
  echo ">>> Generasi klausul (LLM+LoRA) -> Word + DB ..."
  local opts=""
  [ "${TO_DB:-0}" = "1" ] && opts="--to-db"
  $PY finetune/generate_clauses.py --output "$OUTPUT" --split "${GEN_SPLIT:-test}" \
      --model "${LORA_MODEL:-finetune/base-qwen-4bit}" --adapter finetune/adapters \
      --docx-dir "$OUTPUT/generated_docx" $opts
}

run_db() {
  echo ">>> [3/3] Muat ke MySQL ($MYSQL_USER@$MYSQL_HOST:$MYSQL_PORT/$MYSQL_DB) ..."
  echo "    (pastikan skema sudah dibuat: \$ $PY db/mysql_store.py --init)"
  $PY db/mysql_store.py --okupasi "$OKUPASI" --load --split --output "$OUTPUT"
  echo "    Selesai. Verifikasi: mysql -u $MYSQL_USER -p $MYSQL_DB < verify.sql"
}

run_sql() {
  echo ">>> Membuat file SQL siap-impor ..."
  $PY db/export_sql.py --okupasi "$OKUPASI" --split --output "$OUTPUT" \
      --out "$OUTPUT/insert_dataset.sql"
  echo "    Impor manual: mysql -u $MYSQL_USER -p $MYSQL_DB < $OUTPUT/insert_dataset.sql"
}

case "$step" in
  extract)      run_extract ;;
  split)        run_split ;;
  selection)    run_selection ;;
  loradata)     run_lora_data ;;
  instructions) run_instructions ;;
  train-risk)   run_train_risk ;;
  infer-risk)   run_infer_risk ;;
  generate)     run_generate ;;
  eval-sim)     run_eval_sim ;;
  db)           run_db ;;
  dbtest)       run_dbtest ;;
  sql)          run_sql ;;
  all)
    # Pipeline penuh. Dengan TO_DB=1, SETIAP tahap menyimpan langsung ke MySQL
    # otomatis (cases+entitas+embedding+okupasi+label, split, clause selection,
    # train instruction). Tanpa TO_DB, semua hanya menulis file.
    run_extract; run_split; run_selection; run_lora_data; run_instructions
    if [ "${TO_DB:-0}" != "1" ]; then
      echo "    (mode file: jalankan 'TO_DB=1 ./run_pipeline.sh' agar semua otomatis ke DB,"
      echo "     atau 'python db/mysql_store.py --load --split' untuk memuat dari file.)"
    fi ;;
  *) echo "Argumen tidak dikenal: $step (pakai: extract|split|selection|loradata|instructions|db|dbtest|sql|all)"; exit 1 ;;
esac

echo ""
echo "=== SELESAI ($step) ==="
