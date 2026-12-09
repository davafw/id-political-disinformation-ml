import os
import re
import pickle
import numpy as np
import streamlit as st
import nltk
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Deteksi Disinformasi Politik ID",
    page_icon="🛡️",
    layout="centered"
)

# --- STYLING MINIMALIS BIRU-PUTIH ---
st.markdown("""
<style>
    .main-title { color: #0B5ED7; font-weight: 700; margin-bottom: 0.2rem; }
    .subtitle { color: #5C6B7A; font-size: 0.95rem; margin-bottom: 1.5rem; }
    .result-box-fact {
        background-color: #E8F4FD; border-left: 5px solid #0B5ED7;
        padding: 1rem 1.2rem; border-radius: 8px; margin-top: 1rem;
    }
    .result-box-hoax {
        background-color: #FDECEC; border-left: 5px solid #DC3545;
        padding: 1rem 1.2rem; border-radius: 8px; margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- KONSTANTA PREPROCESSING (IDENTIK DENGAN NOTEBOOK 02–06) ---
MAX_LEN = 150

MEDIA_LEAK_WORDS = [
    r'\bcnn indonesia\b', r'\bcnnindonesia\b', r'\bcnn\b',
    r'\bkompas\.com\b', r'\bkompas\b', r'\btempo\.co\b', r'\btempo\b',
    r'\bturnbackhoax\.id\b', r'\bturnbackhoax\b', r'\bmafindo\b',
    r'\bsalah\b', r'\bpenjelasan\b', r'\bnarasi\b', r'\breferensi\b',
    r'\bhasil periksa fakta\b', r'\bperiksa fakta\b', r'\bbaca juga\b',
    r'\bpewarta\b', r'\beditor\b', r'\bjakarta\b',
    r'\bnan\b', r'\bhoax\b', r'\bhoaks\b'
]

POLITICAL_ENTITIES = [
    r'\bjoko widodo\b', r'\bjokowi\b', r'\bprabowo subianto\b', r'\bprabowo\b',
    r'\banies baswedan\b', r'\banies\b', r'\bganjar pranowo\b', r'\bganjar\b',
    r'\bgibran\b', r'\bmegawati\b', r'\broy suryo\b', r'\bmahfud\b',
    r'\bugm\b', r'\bpdip\b', r'\bgerindra\b', r'\bgolkar\b', r'\bnasdem\b'
]

@st.cache_resource
def load_resources():
    try:
        from nltk.corpus import stopwords
        stop_id = set(stopwords.words('indonesian'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        from nltk.corpus import stopwords
        stop_id = set(stopwords.words('indonesian'))

    model_path = os.path.join("model", "best_dl_model.keras")
    tok_path   = os.path.join("model", "tokenizer_dl.pkl")

    model = keras.models.load_model(model_path)
    with open(tok_path, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer, stop_id

def clean_and_mask_text(text: str, stop_id: set) -> str:
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)
    text = re.sub(r'<.*?>|@\w+|#\w+|\[.*?\]', ' ', text)
    for p in MEDIA_LEAK_WORDS:
        text = re.sub(p, ' ', text)
    for p in POLITICAL_ENTITIES:
        text = re.sub(p, ' tokohpublik ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [w for w in text.split() if w not in stop_id and len(w) > 2]
    return " ".join(tokens)

# --- HEADER ---
st.markdown('<h1 class="main-title">🛡️ Penyaring Awal Disinformasi Politik Indonesia</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Prototipe Deep Learning (Neural Network — Exp-3 Smooth Batch | Test Accuracy 98,29% | F1-Score 0,9734) '
    'untuk mendukung SDG 16 Target 16.10.</p>',
    unsafe_allow_html=True
)

# Muat model & tokenizer
try:
    model, tokenizer, STOPWORDS_ID = load_resources()
except Exception as e:
    st.error(f"Gagal memuat model/tokenizer dari folder `model/`: {e}")
    st.stop()

# --- SIDEBAR INFORMASI MODEL ---
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.write("**Arsitektur:** Embedding (32) + GlobalAveragePooling1D + Dense(64) + Dense(32) + Sigmoid")
    st.write("**Dataset:** 30.909 artikel bersih (CNN, Kompas, Tempo, TurnBackHoax)")
    st.divider()
    st.metric("Test Accuracy", "98.29%")
    st.metric("Test F1-Score", "0.9734")
    st.metric("Generalization Gap", "0.0182")
    st.divider()
    st.caption(
        "**Catatan Etika (SDG 16.10):** Model ini adalah alat penyaringan awal (*early screening*) "
        "berbasis pola bahasa, bukan penentu kebenaran faktual mutlak. Verifikasi manusia tetap diperlukan."
    )

# --- CONTOH TEKS SIAP KLIK UNTUK DEMO ---
SAMPLE_FACT = (
    "Partai Demokrat Gelar Rapimnas Hari Ini Bahas Agenda Politik Nasional",
    "Dewan Pimpinan Pusat menggelar rapat pimpinan nasional bersama pengurus daerah untuk membahas "
    "agenda konsolidasi organisasi, evaluasi kebijakan publik, serta persiapan tahapan pemilu mendatang "
    "sesuai aturan yang berlaku di Komisi Pemilihan Umum."
)
SAMPLE_HOAX = (
    "GEGER!! Video Bukti Rahasia Ijazah Palsu Dibongkar Akun Facebook Viral Hari Ini",
    "Beredar foto dan video di akun facebook yang mengklaim bukti rahasia terbongkar malam ini, "
    "sebarkan ke semua grup whatsapp sebelum dihapus pemerintah dan media besar!"
)

if "judul_input" not in st.session_state:
    st.session_state.judul_input = ""
if "isi_input" not in st.session_state:
    st.session_state.isi_input = ""

col_btn1, col_btn2, col_btn3 = st.columns(3)
with col_btn1:
    if st.button("📰 Contoh Berita Fakta", use_container_width=True):
        st.session_state.judul_input, st.session_state.isi_input = SAMPLE_FACT
with col_btn2:
    if st.button("⚠️ Contoh Narasi Hoaks", use_container_width=True):
        st.session_state.judul_input, st.session_state.isi_input = SAMPLE_HOAX
with col_btn3:
    if st.button("🧹 Bersihkan Teks", use_container_width=True):
        st.session_state.judul_input, st.session_state.isi_input = "", ""

# --- FORM INPUT ---
judul = st.text_input("Judul Berita / Unggahan", key="judul_input", placeholder="Masukkan judul berita...")
isi   = st.text_area("Isi / Narasi Berita", key="isi_input", height=160, placeholder="Tempelkan isi atau narasi berita politik di sini...")

threshold = st.slider("Ambang Batas Keputusan Hoaks (Threshold)", 0.10, 0.90, 0.50, 0.05)

if st.button("🔍 Analisis Teks", type="primary", use_container_width=True):
    raw_text = f"{judul} {isi}".strip()
    if len(raw_text.split()) < 5:
        st.warning("Masukkan minimal 5 kata agar model dapat membaca pola bahasa dengan baik.")
    else:
        cleaned = clean_and_mask_text(raw_text, STOPWORDS_ID)
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')

        prob_hoax = float(model.predict(padded, verbose=0).ravel()[0])
        prob_fact = 1.0 - prob_hoax
        is_hoax = prob_hoax >= threshold

        if is_hoax:
            st.markdown(
                f'<div class="result-box-hoax">'
                f'<h3>⚠️ Terindikasi Provokatif / Disinformasi (Hoaks)</h3>'
                f'<p>Probabilitas Hoaks: <b>{prob_hoax*100:.2f}%</b> | Probabilitas Fakta: <b>{prob_fact*100:.2f}%</b></p>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-box-fact">'
                f'<h3>✅ Terindikasi Berita Jurnalistik Informatif (Fakta)</h3>'
                f'<p>Probabilitas Fakta: <b>{prob_fact*100:.2f}%</b> | Probabilitas Hoaks: <b>{prob_hoax*100:.2f}%</b></p>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.progress(prob_hoax, text=f"Skor Indikasi Provokatif / Hoaks: {prob_hoax*100:.1f}%")

        with st.expander("🔎 Lihat Hasil Preprocessing & Entity Masking (Transparansi Pipeline)"):
            st.code(cleaned if cleaned else "(Semua kata tersaring)", language="text")
            st.caption("Nama tokoh/partai politik disamarkan menjadi token `tokohpublik` untuk mencegah *keyword overfitting*.")