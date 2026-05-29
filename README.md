# Tri-Modal Fusion — Tahap Ekstraksi Data

Pipeline ekstraksi data untuk underwriting asuransi harta benda (tesis Tri-Modal
Fusion). Ruang lingkup saat ini: **hanya tahap ekstraksi** — menyiapkan dataset
siap training. Tahap LoRA / fine-tuning **belum** dikerjakan.

## Tiga modalitas

| Modalitas | Sumber | Modul | Output |
|-----------|--------|-------|--------|
| Teks | PDF di `dokumen/` (survey/appraisal/SPPA) | `extractors/text_extractor.py` | teks mentah (native + OCR) |
| Visual | gambar di `foto/` | `extractors/visual_extractor.py` | tensor 224×224 siap ViT (`.npy`) |
| Okupasi | `okupasi.pdf` (SEOJK 6/2017) | `extractors/okupasi_reference.py` + `occupancy_extractor.py` | kode okupasi + tarif premi per kelas konstruksi |

Seluruh konteks okupasi **wajib** mengacu pada `okupasi.pdf` (di-parse jadi lookup
452 kode, lalu deskripsi okupasi tiap kasus dicocokkan ke kode tersebut).

## Struktur

```
trimodal/
├── main.py                 # entry point TIPIS (CLI/wiring saja)
├── config.py               # path, parameter, skema label
├── extractors/             # 1 modul = 1 modalitas (terpisah)
│   ├── text_extractor.py
│   ├── visual_extractor.py
│   ├── okupasi_reference.py    # parser okupasi.pdf -> lookup
│   └── occupancy_extractor.py  # match deskripsi -> kode okupasi
├── preprocessing/
│   ├── text_cleaning.py        # cleaning, case folding, normalisasi
│   └── entity_extraction.py    # okupasi, konstruksi, nilai pertanggungan, catatan
├── pipeline/
│   ├── chunking.py             # chunking teks
│   ├── dataset_builder.py      # gabung 3 modalitas + label -> record
│   └── runner.py               # orkestrasi urutan tahap
└── utils/                  # io & logging
```

Urutan tahap (sesuai prioritas): **loading dokumen → preprocessing → ekstraksi
konten → chunking/labeling → output dataset siap training.** Tiap modalitas
diproses oleh modulnya sendiri lalu disinkronkan per `case_id`.

## Struktur dataset yang diharapkan

```
dataset/
├── okupasi.pdf                       # referensi okupasi (WAJIB)
├── <Nama Kasus>/
│   ├── dokumen/  *.pdf               # modalitas teks
│   ├── foto/     *.jpeg/png          # modalitas visual
│   └── meta.json                     # (opsional) label BEQA: kelas_risiko + klausul_khusus
```

## Cara menjalankan

Dependensi Python: `pip install -r requirements.txt`.
OCR butuh `tesseract-ocr` + data bahasa Indonesia (`tesseract-ocr-ind`), atau
unduh `ind.traineddata` ke sebuah folder lalu set `TESSDATA_PREFIX`.

Ada dua cara menjalankan (keduanya didukung):

```bash
# (a) dari DALAM folder proyek (yang berisi main.py) -- paling praktis:
python main.py

# (b) sebagai modul, dari folder INDUK paket:
python -m trimodal.main

# uji cepat: batasi OCR + tentukan lokasi data bahasa OCR
TESSDATA_PREFIX=/path/tessdata python main.py --max-ocr-pages 4 --tessdata /path/tessdata
```

`okupasi.pdf` dicari otomatis di `dataset/okupasi.pdf` lalu di root proyek
(sebelah `main.py`); tentukan manual dengan `--okupasi path/okupasi.pdf` bila perlu.
Catatan: jangan ikut menyalin baris komentar yang diawali `#` ke terminal.

## Output

```
output/
├── dataset.jsonl                 # 1 baris = 1 kasus (3 modalitas + label) -> siap training
├── train_instruction.jsonl       # contoh instruksi LoRA (hanya jika label terisi) — DISIAPKAN, belum di-train
├── cases/<case_id>.json           # record detail per kasus
└── preprocessed_foto/<case_id>/foto*.npy   # tensor 3×224×224 siap ViT
```

Tiap record memuat `status` (`complete`/`partial`) dan `missing` untuk audit
kelengkapan (mis. foto < 3, tanpa dokumen, okupasi tak match, label belum diisi).

## Tahap lanjutan (belum dikerjakan)

- Embedding ViT: `VisualExtractor.embed_with_vit()` — aktifkan `compute_vit_embedding`
  di config, jalankan di lingkungan ber-GPU (mis. Macbook M1) saat torch+timm siap.
- Embedding teks (indoBERT), cross-attention fusion, klasifikasi risiko, dan
  generasi klausul dengan LoRA — menyusul setelah ekstraksi divalidasi.
