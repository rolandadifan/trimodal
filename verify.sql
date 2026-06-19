-- =====================================================================
-- verify.sql  --  Cek isi database seluruh pipeline Tri-Modal Fusion
-- Jalankan: mysql -h <host> -u <user> -p <nama_db> < verify.sql
-- =====================================================================

-- 1) Rekap jumlah baris seluruh tabel pipeline
SELECT 'cases' tabel, COUNT(*) baris FROM cases
UNION ALL SELECT 'documents', COUNT(*) FROM documents
UNION ALL SELECT 'text_entities', COUNT(*) FROM text_entities
UNION ALL SELECT 'text_chunks', COUNT(*) FROM text_chunks
UNION ALL SELECT 'text_embeddings', COUNT(*) FROM text_embeddings
UNION ALL SELECT 'images', COUNT(*) FROM images
UNION ALL SELECT 'image_embeddings', COUNT(*) FROM image_embeddings
UNION ALL SELECT 'visual_embeddings', COUNT(*) FROM visual_embeddings
UNION ALL SELECT 'occupancy_match', COUNT(*) FROM occupancy_match
UNION ALL SELECT 'labels', COUNT(*) FROM labels
UNION ALL SELECT 'dataset_split', COUNT(*) FROM dataset_split
UNION ALL SELECT 'clause_selection', COUNT(*) FROM clause_selection
UNION ALL SELECT 'train_instructions', COUNT(*) FROM train_instructions
UNION ALL SELECT 'risk_classification', COUNT(*) FROM risk_classification
UNION ALL SELECT 'visual_attributes', COUNT(*) FROM visual_attributes
UNION ALL SELECT 'generated_clauses', COUNT(*) FROM generated_clauses
UNION ALL SELECT 'evaluation_log', COUNT(*) FROM evaluation_log;

-- 2) Pembagian train/test (harus train=50, test=10)
SELECT split, COUNT(*) jumlah FROM dataset_split GROUP BY split;

-- 3) Hasil klasifikasi risiko (fusion)
SELECT case_id, kelas_risiko, prob_low, prob_medium, prob_high
FROM risk_classification ORDER BY case_id LIMIT 10;

-- 4) Atribut visual turunan
SELECT case_id, structural_vulnerability_index, damage_severity_score,
       damage_level, risk_visual
FROM visual_attributes ORDER BY case_id LIMIT 10;

-- 5) Klausul hasil generasi LLM+LoRA
SELECT case_id, LEFT(klausul_text,120) AS klausul_awal, model_name, created_at
FROM generated_clauses ORDER BY created_at DESC LIMIT 10;

-- 6) Train instruction
SELECT split, COUNT(*) FROM train_instructions GROUP BY split;
