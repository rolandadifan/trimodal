-- =====================================================================
-- schema.sql  --  Skema penyimpanan hasil ekstraksi Tri-Modal Fusion (MySQL)
-- =====================================================================
-- Menyimpan SELURUH keluaran tahap ekstraksi tiga modalitas (teks, visual,
-- okupasi) + label ground-truth BEQA, sehingga siap dipakai pada tahap fusi,
-- klasifikasi risiko, dan generasi klausul (LLM+LoRA).
--
-- Konvensi:
--   * Engine InnoDB (mendukung FOREIGN KEY) + utf8mb4 (aman untuk teks Indonesia).
--   * Kunci utama kasus = case_id (slug, mis. 'hotel_teraskita_jakarta').
--   * Semua tabel anak ON DELETE CASCADE terhadap `cases`.
--   * Vektor embedding disimpan sebagai JSON (vector_json) + path file .npy.
--
-- Jalankan: mysql -u <user> -p <db> < db/schema.sql
--           atau: python -m trimodal.db.mysql_store --init
-- =====================================================================

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 0;

-- --------------------------------------------------------------------- #
-- MASTER: referensi okupasi (hasil parse okupasi.pdf / SEOJK 6/2017)
-- --------------------------------------------------------------------- #
CREATE TABLE IF NOT EXISTS okupasi_reference (
    kode            VARCHAR(8)   NOT NULL,
    keterangan      TEXT         NULL,
    is_heading      TINYINT(1)   NOT NULL DEFAULT 0,
    k1_bawah        DECIMAL(8,4) NULL,   -- tarif per-mil (‰) Kelas Konstruksi 1
    k1_atas         DECIMAL(8,4) NULL,
    k2_bawah        DECIMAL(8,4) NULL,
    k2_atas         DECIMAL(8,4) NULL,
    k3_bawah        DECIMAL(8,4) NULL,
    k3_atas         DECIMAL(8,4) NULL,
    PRIMARY KEY (kode)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- --------------------------------------------------------------------- #
-- INTI: satu baris per kasus underwriting
-- --------------------------------------------------------------------- #
CREATE TABLE IF NOT EXISTS cases (
    case_id     VARCHAR(128) NOT NULL,
    nama_objek  VARCHAR(255) NOT NULL,
    status      ENUM('complete','partial') NOT NULL DEFAULT 'partial',
    missing     JSON NULL,                 -- daftar komponen yang belum lengkap
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (case_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- --------------------------------------------------------------------- #
-- MODALITAS TEKS
-- --------------------------------------------------------------------- #
-- Dokumen sumber (PDF) per kasus
CREATE TABLE IF NOT EXISTS documents (
    id          BIGINT NOT NULL AUTO_INCREMENT,
    case_id     VARCHAR(128) NOT NULL,
    filename    VARCHAR(255) NOT NULL,
    n_pages     INT NULL,
    method      ENUM('native','ocr','mixed','none') NULL,  -- asal teks
    n_ocr_pages INT NULL,
    PRIMARY KEY (id),
    KEY ix_documents_case (case_id),
    CONSTRAINT fk_documents_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Entitas risiko hasil ekstraksi rule-based (1:1 dengan kasus)
CREATE TABLE IF NOT EXISTS text_entities (
    case_id             VARCHAR(128) NOT NULL,
    okupasi_teks        VARCHAR(255) NULL,
    jenis_konstruksi    JSON NULL,          -- {lantai,dinding,atap,kerangka}
    kelas_konstruksi    TINYINT NULL,       -- 1/2/3 (heuristik material)
    nilai_pertanggungan BIGINT NULL,        -- IDR
    catatan_surveyor    JSON NULL,          -- daftar temuan/catatan
    PRIMARY KEY (case_id),
    CONSTRAINT fk_entities_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Potongan teks (chunk) untuk persiapan embedding/training
CREATE TABLE IF NOT EXISTS text_chunks (
    id          BIGINT NOT NULL AUTO_INCREMENT,
    case_id     VARCHAR(128) NOT NULL,
    chunk_index INT NOT NULL,
    chunk_id    VARCHAR(160) NOT NULL,
    text        MEDIUMTEXT NULL,
    n_words     INT NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_chunk (case_id, chunk_index),
    CONSTRAINT fk_chunks_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Embedding teks IndoBERT (token CLS) -- 1:1 dengan kasus
CREATE TABLE IF NOT EXISTS text_embeddings (
    case_id        VARCHAR(128) NOT NULL,
    model_name     VARCHAR(128) NOT NULL,  -- indobenchmark/indobert-base-p1
    pooling        VARCHAR(16)  NOT NULL,  -- cls | mean
    dim            INT NOT NULL,           -- 768
    n_tokens       INT NULL,
    n_windows      INT NULL,
    vector_json    JSON NULL,              -- vektor (array float) bila disimpan di DB
    embedding_path VARCHAR(512) NULL,      -- lokasi .npy
    has_embedding  TINYINT(1) NOT NULL DEFAULT 0,
    PRIMARY KEY (case_id),
    CONSTRAINT fk_textemb_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- --------------------------------------------------------------------- #
-- MODALITAS VISUAL
-- --------------------------------------------------------------------- #
-- Foto inspeksi + tensor pra-proses 224x224 (.npy)
CREATE TABLE IF NOT EXISTS images (
    id                BIGINT NOT NULL AUTO_INCREMENT,
    case_id           VARCHAR(128) NOT NULL,
    filename          VARCHAR(255) NOT NULL,
    path              VARCHAR(512) NULL,
    image_type        VARCHAR(32) NULL,    -- eksterior|interior|proteksi_kebakaran|lingkungan|unknown
    width             INT NULL,
    height            INT NULL,
    ok                TINYINT(1) NOT NULL DEFAULT 1,
    preprocessed_path VARCHAR(512) NULL,   -- tensor .npy siap ViT
    error             VARCHAR(255) NULL,
    PRIMARY KEY (id),
    KEY ix_images_case (case_id),
    CONSTRAINT fk_images_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Embedding visual ViT PER FOTO (token CLS). Dikaitkan via case_id + filename
-- agar mudah di-bulk-insert tanpa bergantung pada id auto-increment images.
CREATE TABLE IF NOT EXISTS image_embeddings (
    id             BIGINT NOT NULL AUTO_INCREMENT,
    case_id        VARCHAR(128) NOT NULL,
    filename       VARCHAR(255) NOT NULL,
    image_type     VARCHAR(32) NULL,
    model_name     VARCHAR(128) NOT NULL,     -- vit_base_patch16_224
    pooling        VARCHAR(16) NULL,          -- cls | mean
    dim            INT NOT NULL,
    vector_json    JSON NULL,
    embedding_path VARCHAR(512) NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_imgemb (case_id, filename),
    KEY ix_imgemb_case (case_id),
    CONSTRAINT fk_imgemb_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Embedding visual AGREGAT per kasus (mean-pool antar-foto) -- siap fusi multimodal
CREATE TABLE IF NOT EXISTS visual_embeddings (
    case_id        VARCHAR(128) NOT NULL,
    model_name     VARCHAR(128) NOT NULL,     -- vit_base_patch16_224
    pooling        VARCHAR(16) NULL,          -- cls | mean (per-foto)
    agg_method     VARCHAR(16) NULL,          -- mean | max (antar-foto)
    dim            INT NOT NULL,              -- 768
    n_images       INT NULL,
    vector_json    JSON NULL,
    embedding_path VARCHAR(512) NULL,
    has_embedding  TINYINT(1) NOT NULL DEFAULT 0,
    PRIMARY KEY (case_id),
    CONSTRAINT fk_visemb_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Atribut visual turunan + klasifikasi risiko visual (KELUARAN tahap pelatihan).
-- Dikosongkan saat ekstraksi; diisi oleh classifier ViT setelah dilatih (Bab III).
CREATE TABLE IF NOT EXISTS visual_attributes (
    case_id                       VARCHAR(128) NOT NULL,
    structural_vulnerability_index DECIMAL(6,4) NULL,  -- indeks kerentanan struktur
    damage_severity_score          DECIMAL(6,4) NULL,  -- skor tingkat keparahan kerusakan
    damage_level                   ENUM('minor','moderate') NULL,
    risk_visual                    ENUM('low','medium','high') NULL,
    prob_low                       DECIMAL(6,5) NULL,
    prob_medium                    DECIMAL(6,5) NULL,
    prob_high                      DECIMAL(6,5) NULL,
    model_version                  VARCHAR(64) NULL,
    PRIMARY KEY (case_id),
    CONSTRAINT fk_visattr_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- --------------------------------------------------------------------- #
-- MODALITAS OKUPASI (acuan okupasi.pdf)
-- --------------------------------------------------------------------- #
-- Hasil pencocokan okupasi terpilih (1:1 dengan kasus)
CREATE TABLE IF NOT EXISTS occupancy_match (
    case_id            VARCHAR(128) NOT NULL,
    query              VARCHAR(512) NULL,
    query_source       ENUM('label','text','nama_kasus','none') NULL,
    kelas_konstruksi   TINYINT NULL,
    matched            TINYINT(1) NOT NULL DEFAULT 0,
    matched_kode       VARCHAR(8) NULL,
    matched_keterangan TEXT NULL,
    score              DECIMAL(6,2) NULL,  -- skor fuzzy
    rerank_score       DECIMAL(6,2) NULL,  -- skor gabungan (fuzzy+overlap)
    tarif_bawah        DECIMAL(8,4) NULL,
    tarif_atas         DECIMAL(8,4) NULL,
    diverifikasi_manual TINYINT(1) NOT NULL DEFAULT 0,
    PRIMARY KEY (case_id),
    KEY ix_occ_kode (matched_kode),
    CONSTRAINT fk_occ_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE,
    CONSTRAINT fk_occ_kode FOREIGN KEY (matched_kode)
        REFERENCES okupasi_reference (kode) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Kandidat okupasi (top-k) untuk audit & verifikasi manual
CREATE TABLE IF NOT EXISTS occupancy_candidates (
    id              BIGINT NOT NULL AUTO_INCREMENT,
    case_id         VARCHAR(128) NOT NULL,
    rank_no         INT NOT NULL,
    kode            VARCHAR(8) NULL,
    keterangan      TEXT NULL,
    score           DECIMAL(6,2) NULL,
    keyword_overlap DECIMAL(5,3) NULL,
    rerank_score    DECIMAL(6,2) NULL,
    PRIMARY KEY (id),
    KEY ix_occcand_case (case_id),
    CONSTRAINT fk_occcand_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- --------------------------------------------------------------------- #
-- LABEL & HASIL HILIR (untuk training & evaluasi)
-- --------------------------------------------------------------------- #
-- Label ground-truth BEQA (1:1 dengan kasus)
CREATE TABLE IF NOT EXISTS labels (
    case_id        VARCHAR(128) NOT NULL,
    kelas_risiko   ENUM('low','medium','high','') NOT NULL DEFAULT '',
    klausul_khusus MEDIUMTEXT NULL,
    sumber_label   VARCHAR(64) NOT NULL DEFAULT 'BEQA',
    PRIMARY KEY (case_id),
    CONSTRAINT fk_labels_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- --------------------------------------------------------------------- #
-- PEMBAGIAN DATASET (train/test) -- sesuai Bab III (sampling & ukuran sampel)
-- --------------------------------------------------------------------- #
-- Registry split per kasus. Dipisah dari `cases` agar provenance split
-- (metode, seed, rasio) terekam dan mendukung re-split / k-fold tanpa
-- mengubah tabel inti. dup_group menjaga kasus duplikat tetap satu sisi
-- (mencegah kebocoran data train<->test).
CREATE TABLE IF NOT EXISTS dataset_split (
    case_id       VARCHAR(128) NOT NULL,
    split         ENUM('train','test','unassigned') NOT NULL DEFAULT 'unassigned',
    stratum       VARCHAR(64) NULL,       -- kunci stratifikasi (kelas risiko/okupasi)
    dup_group     VARCHAR(64) NULL,       -- id grup duplikat (NULL bila unik)
    is_eligible   TINYINT(1) NOT NULL DEFAULT 0,  -- memenuhi kriteria kelengkapan Bab III
    has_label     TINYINT(1) NOT NULL DEFAULT 0,  -- punya label klausul BEQA (wajib utk test)
    method        VARCHAR(32) NULL,       -- mis. 'stratified_seeded'
    seed          INT NULL,
    ratio_test    DECIMAL(4,3) NULL,      -- porsi test (mis. 0.167 utk 10/60)
    assigned_at   TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (case_id),
    KEY ix_split (split),
    KEY ix_split_dup (dup_group),
    CONSTRAINT fk_split_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Hasil klasifikasi risiko model (cross-attention fusion) -- tahap lanjutan
CREATE TABLE IF NOT EXISTS risk_classification (
    id            BIGINT NOT NULL AUTO_INCREMENT,
    case_id       VARCHAR(128) NOT NULL,
    kelas_risiko  ENUM('low','medium','high') NULL,
    prob_low      DECIMAL(6,5) NULL,
    prob_medium   DECIMAL(6,5) NULL,
    prob_high     DECIMAL(6,5) NULL,
    risk_vector_path VARCHAR(512) NULL,    -- vektor risiko gabungan (.npy)
    model_version VARCHAR(64) NULL,
    created_at    TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY ix_risk_case (case_id),
    CONSTRAINT fk_risk_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Hasil mesin pemilihan klausul (rule-based) -- memetakan risiko -> komponen klausul
CREATE TABLE IF NOT EXISTS clause_selection (
    case_id        VARCHAR(128) NOT NULL,
    kelas_risiko   ENUM('low','medium','high') NULL,  -- risiko yang dipakai sbg input
    risk_source    VARCHAR(32) NULL,                  -- label | classifier
    deductible     VARCHAR(255) NULL,                 -- ketentuan deductible
    subjectivity   JSON NULL,                         -- daftar syarat/subjectivity
    extensions     JSON NULL,                         -- perluasan jaminan
    exclusions     JSON NULL,                         -- pengecualian
    base_clauses   JSON NULL,                         -- klausul standar
    summary        MEDIUMTEXT NULL,                   -- ringkasan teks komponen klausul
    rule_version   VARCHAR(32) NULL,
    created_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (case_id),
    CONSTRAINT fk_clausesel_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Draft klausul hasil generasi LLM+LoRA -- tahap lanjutan
CREATE TABLE IF NOT EXISTS generated_clauses (
    id            BIGINT NOT NULL AUTO_INCREMENT,
    case_id       VARCHAR(128) NOT NULL,
    klausul_text  MEDIUMTEXT NULL,
    prompt        MEDIUMTEXT NULL,         -- prompt input ke LLM
    params_json   JSON NULL,              -- parameter generasi (model, adapter, temperature, dll)
    docx_path     VARCHAR(512) NULL,      -- lokasi dokumen Word hasil
    model_name    VARCHAR(128) NULL,       -- base LLM + adapter LoRA
    skor_pakar    DECIMAL(4,2) NULL,       -- hasil evaluasi BEQA (opsional)
    created_at    TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY ix_clause_case (case_id),
    CONSTRAINT fk_clause_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Data instruksi latih (train instruction) untuk fine-tuning LoRA.
-- Tiap baris = satu contoh chat (system/user/assistant) yang dirakit dari profil
-- risiko tri-modal + label klausul BEQA. Terhubung ke kasus & mengikuti split.
CREATE TABLE IF NOT EXISTS train_instructions (
    case_id        VARCHAR(128) NOT NULL,
    split          ENUM('train','test','unassigned') NULL,
    system_prompt  MEDIUMTEXT NULL,
    user_prompt    MEDIUMTEXT NULL,      -- profil risiko (input model)
    target_output  MEDIUMTEXT NULL,      -- klausul khusus (target = label BEQA)
    messages_json  JSON NULL,            -- format chat penuh (untuk MLX-LM)
    source         VARCHAR(48) NULL,     -- mis. build_lora_data
    created_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (case_id),
    KEY ix_instr_split (split),
    CONSTRAINT fk_instr_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Evaluasi kecocokan klausul (cosine similarity hasil vs acuan) pada data uji.
-- self_cosine    = kemiripan klausul hasil vs klausul acuan kasus itu sendiri.
-- baseline_cosine= rata-rata kemiripan hasil vs acuan kasus LAIN (lantai template).
-- status         = cocok/cukup/kurang (ambang absolut) ; better_than_baseline
--                  menandai apakah self_cosine > baseline (uji relatif).
CREATE TABLE IF NOT EXISTS clause_similarity (
    case_id             VARCHAR(128) NOT NULL,
    split               VARCHAR(16) NULL,
    self_cosine         DECIMAL(6,4) NULL,
    baseline_cosine     DECIMAL(6,4) NULL,
    margin              DECIMAL(7,4) NULL,   -- self_cosine - baseline_cosine
    status              ENUM('cocok','cukup','kurang') NULL,
    better_than_baseline TINYINT(1) NULL,
    embed_model         VARCHAR(128) NULL,
    pooling             VARCHAR(16) NULL,
    ref_len             INT NULL,            -- panjang klausul acuan (karakter)
    gen_len             INT NULL,            -- panjang klausul hasil (karakter)
    created_at          TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (case_id),
    CONSTRAINT fk_simil_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Log evaluasi pakar BEQA per kriteria (tahap evaluasi)
CREATE TABLE IF NOT EXISTS evaluation_log (
    id             BIGINT NOT NULL AUTO_INCREMENT,
    case_id        VARCHAR(128) NOT NULL,
    evaluator      VARCHAR(128) NULL,
    relevansi      TINYINT NULL,           -- skor 1-5
    spesifikasi    TINYINT NULL,
    konsistensi    TINYINT NULL,
    kepatuhan      TINYINT NULL,
    kelayakan      TINYINT NULL,
    skor_total     DECIMAL(4,2) NULL,
    catatan        MEDIUMTEXT NULL,
    created_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY ix_eval_case (case_id),
    CONSTRAINT fk_eval_case FOREIGN KEY (case_id)
        REFERENCES cases (case_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

SET FOREIGN_KEY_CHECKS = 1;
