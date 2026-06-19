-- =====================================================================
-- migrate_visual.sql  --  Migrasi skema untuk modalitas VISUAL (ViT)
-- Jalankan SEKALI pada database yang sudah ada SEBELUM modul visual dipakai:
--    mysql -u <user> -p <nama_db> < db/migrate_visual.sql
-- Setelah itu, tabel baru (visual_embeddings, visual_attributes) dan struktur
-- image_embeddings yang diperbarui akan dibuat oleh: python db/mysql_store.py --init
-- =====================================================================

-- 1) Tambah kolom jenis foto pada tabel images (eksterior/interior/dll)
ALTER TABLE images ADD COLUMN image_type VARCHAR(32) NULL AFTER path;

-- 2) image_embeddings versi lama (berbasis image_id) diganti versi berbasis
--    case_id + filename. Tabel ini sebelumnya kosong (embedding belum pernah
--    dihitung), jadi aman di-drop lalu dibuat ulang oleh --init.
DROP TABLE IF EXISTS image_embeddings;

-- 3) Jalankan setelah ini:  python db/mysql_store.py --init
--    (membuat image_embeddings baru, visual_embeddings, visual_attributes via
--     CREATE TABLE IF NOT EXISTS)
