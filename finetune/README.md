# Fine-Tuning LoRA — LLM Generator Klausul (Mac Mini M4)

Tahap ini melatih LLM (via **LoRA**) untuk menyusun **draf klausul khusus** yang
formal/legal berdasarkan **profil risiko tri-modal** (okupasi+tarif dari
`okupasi.pdf`, entitas teks, ringkasan visual, dan kelas risiko low/medium/high).
Ini bagian "Generasi Klausul Menggunakan LLM dengan LoRA" pada tesis.

> Catatan arsitektur: pipeline tesis punya **dua** komponen terlatih — (A) fusi
> tri-modal + klasifikasi risiko (ViT + indoBERT + embedding okupasi →
> cross-attention → low/medium/high), dan (B) **LLM + LoRA** untuk redaksi klausul.
> Folder ini menangani **(B)**. Kelas risiko dari (A) menjadi salah satu input prompt;
> sementara (A) belum dilatih, gunakan `kelas_risiko` dari label sebagai input.

## Kenapa MLX (bukan PyTorch/HF langsung)?

Tesis menyebut PyTorch/HF Transformers, tetapi di Apple Silicon jalur paling
efisien adalah **MLX-LM** (framework native Apple, LoRA di atas model 4-bit,
hemat unified memory). Teknik tetap LoRA/PEFT yang sama. Jika penguji meminta
implementasi HF literal, lihat bagian "Alternatif HF + MPS" di bawah.

## Pilih model sesuai RAM Mac Mini M4

| RAM (unified) | Rekomendasi model (4-bit) | Catatan |
|---|---|---|
| **16 GB** | `mlx-community/Qwen2.5-3B-Instruct-4bit` | Aman, Indonesia cukup baik untuk ukurannya |
| **24 GB** | `aisingapore/Llama-SEA-LION-v3-8B-IT` atau `GoToCompany/...sahabatai...` (konversi 4-bit), atau `mlx-community/Qwen2.5-7B-Instruct-4bit` | 8B 4-bit + LoRA nyaman; SEA-LION/Sahabat-AI = khusus Indonesia |
| **32 GB** | sama seperti 24GB, boleh naikkan `num_layers`/`max_seq_length` | |
| **48–64 GB** (M4 Pro) | `mlx-community/Qwen2.5-14B-Instruct-4bit` atau SEA-LION lebih besar | Untuk tugas ini 7–8B sudah memadai; lebih besar belum tentu lebih baik |

Untuk tesis berbahasa Indonesia, **SEA-LION / Sahabat-AI (8B)** paling sesuai bila
RAM ≥ 24GB. Bila modelnya belum tersedia versi MLX 4-bit, konversi sekali:

```bash
mlx_lm.convert --hf-path aisingapore/Llama-SEA-LION-v3-8B-IT -q --q-bits 4 \
  --mlx-path finetune/base-sealion-4bit
# lalu set  model: "finetune/base-sealion-4bit"  di lora_config.yaml
```

## Langkah lengkap

```bash
# 0) instal (di venv proyek)
pip install mlx-lm pyyaml

# 1) siapkan label: isi okupasi otomatis + sediakan kolom label kosong
python finetune/prepare_labels.py --prefill

# 2) ISI MANUAL tiap dataset/<kasus>/meta.json:
#    - label.kelas_risiko   : low / medium / high
#    - label.klausul_khusus : teks klausul final yang disetujui BEQA (ground truth)
#    (sekalian verifikasi okupasi.kode_okupasi; set diverifikasi_manual: true)

# 3) cek kesiapan
python finetune/prepare_labels.py --check

# 4) jalankan ulang ekstraksi agar label masuk ke output/cases
python main.py

# 5) bangun data latih (format chat MLX, split 80/20)
python finetune/build_lora_data.py --output output --out finetune/data

# 6) latih LoRA
mlx_lm.lora --config finetune/lora_config.yaml
#    (atau tanpa yaml:)
# mlx_lm.lora --model mlx-community/Qwen2.5-3B-Instruct-4bit --train \
#     --data finetune/data --iters 300 --batch-size 1 --num-layers 16

# 7) evaluasi di test set (bila ada)
mlx_lm.lora --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --adapter-path finetune/adapters --test --data finetune/data

# 8) coba generate
mlx_lm.generate --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --adapter-path finetune/adapters --max-tokens 300 \
  --prompt "Objek: gudang elpiji. Okupasi 2937 warehouse. Kelas risiko: medium. Susun draf klausul khusus."

# 9) (opsional) gabung adapter ke model -> model mandiri
mlx_lm.fuse --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --adapter-path finetune/adapters --save-path finetune/model-fused
```

## Hyperparameter untuk dataset kecil

Dataset tesis kecil (≈50–100, saat ini < 15) → **sangat rawan overfit**. Aturan praktis:
- `rank: 8`, `num_layers: 16`, `learning_rate: 1e-5`, `batch_size: 1`.
- `iters` rendah (200–300); berhenti bila **val loss** mulai naik.
- Pantau laporan tiap `steps_per_eval`. Jika val loss naik sejak awal, kecilkan
  `learning_rate` atau `iters`, atau kurangi `rank`.
- Pertimbangkan augmentasi ringan (parafrase profil risiko) untuk menambah variasi.
- Perlakukan hasil sebagai **proof-of-concept**; kualitas final tetap perlu
  validasi pakar (BEQA) sesuai metode tesis.

## Alternatif HF + MPS (jika harus literal sesuai tesis)

Bisa pakai `transformers` + `peft` + `accelerate` dengan `device_map="mps"` dan
LoRA fp16/bf16 (catatan: **QLoRA/bitsandbytes 4-bit tidak berjalan di MPS**, jadi
muat model fp16 — lebih boros memori, jadi pilih model 3B di 16GB). MLX tetap lebih
disarankan untuk M4. Teknik LoRA-nya identik; yang berbeda hanya implementasinya.

## Berkas di folder ini

- `prepare_labels.py` — isi otomatis okupasi + siapkan kolom label; `--check` untuk kesiapan.
- `build_lora_data.py` — rakit `output/` + label → `finetune/data/{train,valid,test}.jsonl` (chat MLX).
- `lora_config.yaml` — konfigurasi LoRA MLX (disetel untuk data kecil).
