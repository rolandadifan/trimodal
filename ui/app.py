#!/usr/bin/env python3
"""
ui/app.py — UI DEMO (Streamlit) Sistem Tri-Modal Fusion
=======================================================
Demo presentasi: unggah DOKUMEN (PDF) + FOTO INSPEKSI lewat antarmuka, lalu
sistem menjalankan pipeline dan menampilkan: ekstraksi teks & entitas, okupasi,
klasifikasi risiko (low/medium/high), pemilihan klausul (rule-based), dan draf
klausul hasil model (LLM+LoRA) yang dapat diunduh sebagai dokumen Word.

Menurun-anggun: bagian yang butuh torch/mlx otomatis dilewati dengan pesan jelas
bila pustaka/model belum tersedia (ekstraksi + okupasi + klausul rule-based tetap jalan).

Jalankan dari folder proyek:
    pip install streamlit
    streamlit run ui/app.py
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

import streamlit as st

# --- bootstrap agar paket 'trimodal' bisa diimpor ---
ROOT = Path(__file__).resolve().parent.parent          # folder trimodal
sys.path.insert(0, str(ROOT.parent))                   # induk trimodal
PKG = ROOT.name

from trimodal import config                                                   # noqa: E402
from trimodal.extractors.text_extractor import TextExtractor                  # noqa: E402
from trimodal.extractors.visual_extractor import VisualExtractor              # noqa: E402
from trimodal.extractors.occupancy_extractor import OccupancyExtractor        # noqa: E402
from trimodal.extractors.okupasi_reference import OccupancyReference          # noqa: E402
from trimodal.preprocessing.text_cleaning import clean_for_entities, normalize_for_model  # noqa: E402
from trimodal.preprocessing.entity_extraction import extract_entities         # noqa: E402
from trimodal.clauses.selection_engine import ClauseSelectionEngine           # noqa: E402
from trimodal.finetune.build_lora_data import SYSTEM_PROMPT, build_user_prompt # noqa: E402

st.set_page_config(page_title="Tri-Modal Fusion — Demo Underwriting", layout="wide")
CFG = config.PipelineConfig()


# --------------------------------------------------------------------------- #
# Sumber daya berat (dimuat sekali, di-cache)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat referensi okupasi (okupasi.pdf)...")
def get_occ_reference():
    pdf = CFG.occupancy.okupasi_pdf
    if not Path(pdf).exists():
        pdf = ROOT / "dataset" / "okupasi.pdf"
    return OccupancyReference.from_pdf(pdf)


@st.cache_resource(show_spinner="Memuat IndoBERT (embedding teks)...")
def get_text_embedder():
    from trimodal.extractors.text_embedding import TextEmbedder
    cfg = config.TextEmbeddingConfig(); cfg.compute_text_embedding = True
    emb = TextEmbedder(cfg)
    if not emb._ensure_model():
        raise RuntimeError("torch/transformers tidak tersedia")
    return emb


@st.cache_resource(show_spinner="Memuat ViT (embedding visual)...")
def get_visual_embedder():
    from trimodal.extractors.visual_embedding import VisualEmbedder
    cfg = config.VisualConfig(); cfg.compute_vit_embedding = True
    emb = VisualEmbedder(cfg)
    if not emb._ensure_model():
        raise RuntimeError("torch/timm tidak tersedia")
    return emb


@st.cache_resource(show_spinner="Memuat model risk classifier...")
def get_risk_model(model_path: str):
    import torch
    from trimodal.fusion.model import TriModalFusion
    ckpt = torch.load(model_path, map_location="cpu")
    c = ckpt["config"]
    m = TriModalFusion(c["text_dim"], c["visual_dim"], c["occ_dim"], d=c["d"], dropout=c["dropout"])
    m.load_state_dict(ckpt["state_dict"]); m.eval()
    return m, torch


@st.cache_resource(show_spinner="Memuat LLM + adapter LoRA...")
def get_llm(model_path: str, adapter_path: str):
    from mlx_lm import load, generate
    model, tok = load(model_path, adapter_path=adapter_path)
    return model, tok, generate


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("⚙️ Pengaturan Demo")
st.sidebar.caption("Tri-Modal Fusion untuk Underwriting Asuransi Harta Benda")
do_embed = st.sidebar.checkbox("Hitung embedding (IndoBERT + ViT)", value=False,
                               help="Butuh torch + transformers + timm.")
do_risk = st.sidebar.checkbox("Klasifikasi risiko (fusion model)", value=False,
                              help="Butuh fusion/risk_model.pt + torch.")
risk_model_path = st.sidebar.text_input("Path model risiko", "fusion/risk_model.pt")
do_llm = st.sidebar.checkbox("Generasi klausul (LLM + LoRA)", value=False,
                             help="Butuh mlx-lm + adapter terlatih.")
base_model = st.sidebar.text_input("Model dasar LLM", "finetune/base-qwen-4bit")
adapter_path = st.sidebar.text_input("Adapter LoRA", "finetune/adapters")
max_tokens = st.sidebar.slider("Maks. token klausul", 128, 1024, 512, 64)

st.title("🏢 Demo Sistem Underwriting Tri-Modal Fusion")
st.markdown("Unggah **dokumen survei/appraisal (PDF)** dan **foto inspeksi**, lalu sistem "
            "mengekstraksi, menilai risiko, dan menyusun draf **klausul khusus**.")

col1, col2 = st.columns(2)
with col1:
    nama_objek = st.text_input("Nama objek pertanggungan", "Objek Demo")
    docs = st.file_uploader("📄 Dokumen (PDF)", type=["pdf"], accept_multiple_files=True)
with col2:
    okupasi_manual = st.text_input("Okupasi (opsional, mis. 'Hotel', 'Gudang')", "")
    fotos = st.file_uploader("🖼️ Foto inspeksi", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True)

run = st.button("🚀 Proses Kasus", type="primary", use_container_width=True)


# --------------------------------------------------------------------------- #
# Proses
# --------------------------------------------------------------------------- #
def _slug(s):
    import re
    return re.sub(r"[\s_-]+", "_", re.sub(r"[^\w\s-]", "", s.strip().lower())).strip("_") or "demo"


if run:
    if not docs and not fotos:
        st.warning("Unggah minimal satu dokumen atau foto.")
        st.stop()

    case_id = _slug(nama_objek)
    tmp = Path(tempfile.mkdtemp()) / case_id
    (tmp / "dokumen").mkdir(parents=True, exist_ok=True)
    (tmp / "foto").mkdir(parents=True, exist_ok=True)
    for f in docs or []:
        (tmp / "dokumen" / f.name).write_bytes(f.getbuffer())
    for f in fotos or []:
        (tmp / "foto" / f.name).write_bytes(f.getbuffer())

    # 1) Ekstraksi teks + entitas
    with st.spinner("Ekstraksi teks & entitas..."):
        ctext = TextExtractor(CFG.text).extract_case(case_id, tmp / "dokumen")
        cleaned = clean_for_entities(ctext.combined_text)
        entities = extract_entities(cleaned, case_id)
    # 2) Visual
    with st.spinner("Pra-pemrosesan foto..."):
        cvisual = VisualExtractor(CFG.visual, preprocessed_root=tmp / "pre").extract_case(case_id, tmp / "foto")
    # 3) Okupasi
    with st.spinner("Pencocokan okupasi (okupasi.pdf)..."):
        occ_ref = get_occ_reference()
        coccupancy = OccupancyExtractor(occ_ref, CFG.occupancy).extract(
            case_id, okupasi_manual or (entities.okupasi_teks or ""),
            entities.kelas_konstruksi, fallback_text=cleaned, case_name=nama_objek)

    # record terpadu (dipakai builder prompt, selection, fusion)
    rec = {"case_id": case_id, "nama_objek": nama_objek,
           "text": {"entities": dataclasses.asdict(entities),
                    "n_documents": ctext.n_documents},
           "visual": {"n_images": cvisual.n_images},
           "occupancy": dataclasses.asdict(coccupancy),
           "label": {"kelas_risiko": "", "klausul_khusus": ""}}

    tabs = st.tabs(["📝 Teks & Entitas", "🖼️ Visual", "🏷️ Okupasi",
                    "⚠️ Risiko", "📋 Klausul Terpilih", "🧾 Draf Klausul"])

    # --- TAB Teks ---
    with tabs[0]:
        e = entities
        c1, c2, c3 = st.columns(3)
        c1.metric("Dokumen", ctext.n_documents)
        c2.metric("Metode", ctext.source_method)
        c3.metric("Nilai Pertanggungan", f"Rp {e.nilai_pertanggungan:,}" if e.nilai_pertanggungan else "—")
        st.write("**Okupasi (teks):**", e.okupasi_teks or "—")
        st.write("**Jenis konstruksi:**", e.jenis_konstruksi or "—")
        st.write("**Kelas konstruksi:**", e.kelas_konstruksi or "—")
        with st.expander("Teks mentah hasil ekstraksi"):
            st.text((ctext.combined_text or "")[:4000] or "(kosong)")

    # --- TAB Visual ---
    with tabs[1]:
        st.write(f"**{cvisual.n_images}** foto valid")
        imgs = [tmp / "foto" / im.filename for im in cvisual.images if im.ok]
        if imgs:
            st.image([str(p) for p in imgs[:12]], width=160)

    # --- TAB Okupasi ---
    with tabs[2]:
        o = coccupancy
        if o.matched:
            st.success(f"Kode {o.matched_kode} — {o.matched_keterangan}")
            st.write(f"Kelas konstruksi: K{o.kelas_konstruksi} · "
                     f"Tarif (per-mil): {o.tarif_bawah}–{o.tarif_atas} · sumber: {o.query_source}")
        else:
            st.warning("Okupasi tidak match meyakinkan — perlu verifikasi manual.")
        if o.candidates:
            st.caption("Kandidat:")
            st.table([{"kode": c.kode, "keterangan": c.keterangan[:60], "skor": c.score}
                      for c in o.candidates])

    # --- embedding (opsional) ---
    text_vec = visual_vec = None
    if do_embed:
        try:
            te = get_text_embedder()
            r = te.embed_text(normalize_for_model(cleaned))
            text_vec = r.vector if r.ok else None
            st.toast("Embedding teks (IndoBERT) OK" if r.ok else "Embedding teks gagal")
        except Exception as exc:
            st.info(f"Embedding teks dilewati: {exc}")
        try:
            ve = get_visual_embedder()
            rv = ve.embed_case(cvisual)
            visual_vec = rv.case_vector if rv.ok else None
            st.toast("Embedding visual (ViT) OK" if rv.ok else "Embedding visual gagal")
        except Exception as exc:
            st.info(f"Embedding visual dilewati: {exc}")

    # --- TAB Risiko ---
    risk_class = None
    with tabs[3]:
        if do_risk and Path(risk_model_path).exists():
            try:
                import numpy as np
                from trimodal.fusion.data import build_occ_features, TEXT_DIM, VISUAL_DIM
                m, torch = get_risk_model(risk_model_path)
                tv = text_vec if text_vec is not None else np.zeros(TEXT_DIM, "float32")
                vv = visual_vec if visual_vec is not None else np.zeros(VISUAL_DIM, "float32")
                ov = build_occ_features(rec)
                with torch.no_grad():
                    logits = m(torch.tensor(tv).unsqueeze(0), torch.tensor(vv).unsqueeze(0),
                               torch.tensor(ov).unsqueeze(0))
                    probs = torch.softmax(logits, 1).numpy()[0]
                classes = ["low", "medium", "high"]
                risk_class = classes[int(probs.argmax())]
                st.metric("Kelas risiko (model)", risk_class.upper())
                st.bar_chart({"probabilitas": {c: float(probs[i]) for i, c in enumerate(classes)}})
                if text_vec is None or visual_vec is None:
                    st.caption("⚠️ sebagian embedding kosong (zero-fill) — aktifkan 'Hitung embedding' untuk hasil penuh.")
            except Exception as exc:
                st.info(f"Klasifikasi risiko dilewati: {exc}")
        if risk_class is None:
            st.warning("Model risiko tidak aktif/tersedia. Pilih kelas risiko manual untuk demo:")
            risk_class = st.selectbox("Kelas risiko", ["low", "medium", "high"], index=1)
        rec["label"]["kelas_risiko"] = risk_class

    # --- TAB Klausul terpilih (rule-based) ---
    with tabs[4]:
        sel = ClauseSelectionEngine().select_from_record(rec)
        st.write(f"**Kelas risiko dipakai:** {sel.kelas_risiko} (sumber: {sel.risk_source})")
        st.write("**Deductible:**", sel.deductible)
        if sel.subjectivity: st.write("**Subjectivity:**"); st.write(sel.subjectivity)
        if sel.extensions: st.write("**Perluasan jaminan:**"); st.write(sel.extensions)
        if sel.exclusions: st.write("**Pengecualian:**"); st.write(sel.exclusions)
        with st.expander("Klausul standar"):
            st.write(sel.base_clauses)

    # --- TAB Draf klausul (LLM) ---
    with tabs[5]:
        user_prompt = build_user_prompt(rec)
        with st.expander("Prompt (profil risiko) yang dikirim ke model"):
            st.text(user_prompt)
        klausul = None
        if do_llm and Path(adapter_path).exists():
            try:
                model, tok, generate = get_llm(base_model, adapter_path)
                messages = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt}]
                prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                with st.spinner("Model menyusun draf klausul..."):
                    klausul = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
                st.text_area("Draf klausul (hasil model)", klausul, height=320)
            except Exception as exc:
                st.info(f"Generasi LLM dilewati: {exc}")
        if klausul is None:
            st.info("Generasi LLM tidak aktif. Menampilkan ringkasan klausul rule-based sebagai draf demo.")
            klausul = ClauseSelectionEngine().select_from_record(rec).summary_text()
            st.text_area("Draf klausul (rule-based)", klausul, height=320)

        # Unduh Word
        try:
            from docx import Document
            doc = Document()
            doc.add_heading("Draf Klausul Khusus — " + nama_objek, level=0)
            doc.add_heading("Profil Risiko", level=1)
            for line in user_prompt.split("\n"):
                if line.strip(): doc.add_paragraph(line, style="List Bullet")
            doc.add_heading("Klausul", level=1)
            for para in klausul.split("\n"):
                doc.add_paragraph(para)
            out = Path(tempfile.gettempdir()) / f"klausul_{case_id}.docx"
            doc.save(str(out))
            st.download_button("⬇️ Unduh dokumen Word", data=out.read_bytes(),
                               file_name=f"klausul_{case_id}.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        except Exception as exc:
            st.caption(f"(Unduh Word tidak tersedia: {exc})")

    st.success("Selesai. Telusuri tiap tab untuk melihat hasil tiap tahap.")
else:
    st.info("Unggah berkas lalu klik **Proses Kasus**. Untuk demo cepat tanpa GPU, "
            "biarkan opsi embedding/risk/LLM nonaktif — ekstraksi, okupasi, dan klausul "
            "rule-based tetap berjalan.")
