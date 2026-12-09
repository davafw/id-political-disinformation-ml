import os
import re
import random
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

# --- STYLING MODERN KONTRAS TINGGI (AMAN DI DARK MODE & LIGHT MODE) ---
st.markdown("""
<style>
    .main-title {
        color: #38BDF8 !important;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #94A3B8 !important;
        font-size: 0.95rem;
        margin-bottom: 1.4rem;
    }
    .result-box-fact {
        background-color: #0D253F !important;
        border: 1px solid #1E4E79;
        border-left: 6px solid #38BDF8 !important;
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }
    .result-box-fact h3 {
        color: #38BDF8 !important;
        margin: 0 0 0.4rem 0 !important;
        font-size: 1.25rem !important;
    }
    .result-box-fact p, .result-box-fact b {
        color: #F0F9FF !important;
        margin: 0 !important;
        font-size: 1rem !important;
    }
    .result-box-hoax {
        background-color: #3B1219 !important;
        border: 1px solid #7F1D1D;
        border-left: 6px solid #F87171 !important;
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }
    .result-box-hoax h3 {
        color: #FCA5A5 !important;
        margin: 0 0 0.4rem 0 !important;
        font-size: 1.25rem !important;
    }
    .result-box-hoax p, .result-box-hoax b {
        color: #FEF2F2 !important;
        margin: 0 !important;
        font-size: 1rem !important;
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

# --- BANK CONTOH ARTIKEL BERDASARKAN POLA DATASET ---
FACT_SAMPLES = [
    (
        "Partai Demokrat Gelar Rapimnas Hari Ini: Bahas Kenaikan Harga BBM hingga Capres",
        "Dewan Pimpinan Pusat menggelar rapat pimpinan nasional bersama pengurus daerah untuk membahas "
        "agenda konsolidasi organisasi, evaluasi kebijakan ekonomi nasional, serta persiapan tahapan "
        "pemilihan umum mendatang sesuai aturan Komisi Pemilihan Umum."
    ),
    (
        "Nadiem: Guru Harusnya Dukung Aturan Tunjangan di RUU Sisdiknas",
        "Menteri Pendidikan Kebudayaan Riset dan Teknologi menyampaikan penjelasan resmi dalam rapat "
        "kerja bersama Komisi X DPR RI terkait skema tunjangan profesi guru serta harmonisasi regulasi "
        "pendidikan nasional agar lebih merata bagi seluruh tenaga pendidik."
    ),
    (
        "Jokowi Umumkan Jadwal Pemilu 2024, Pemerintah Pastikan Anggaran Siap",
        "Presiden menyampaikan keterangan pers usai rapat terbatas di Istana Merdeka mengenai kesiapan "
        "tahapan penyelenggaraan pemilu serentak, dukungan anggaran negara, serta koordinasi antar "
        "kementerian dan lembaga terkait."
    ),
    (
        "Benny K Harman: Banyak Tokoh Bahas Dinamika Koalisi Jelang Pendaftaran",
        "Anggota Komisi III DPR RI menilai komunikasi politik lintas partai masih berlangsung cair "
        "menjelang masa pendaftaran calon presiden dan wakil presiden, seraya menekankan pentingnya "
        "gagasan kebijakan publik yang konkret bagi masyarakat."
    ),
    (
        "KPU Finalisasi Daftar Pemilih Tetap dan Simulasi Pemungutan Suara di Daerah",
        "Komisi Pemilihan Umum menggelar rapat pleno terbuka bersama Badan Pengawas Pemilu dan perwakilan "
        "partai politik guna memastikan akurasi data pemilih serta kesiapan logistik pemungutan suara "
        "di tingkat kabupaten dan kota."
    ),
    (
        "DPR RI dan Pemerintah Sepakati Rancangan Anggaran Pendapatan dan Belanja Negara",
        "Badan Anggaran DPR bersama Kementerian Keuangan menyelesaikan pembahasan tingkat pertama "
        "terkait postur belanja negara tahun depan, termasuk alokasi sektor kesehatan, infrastruktur "
        "dasar, serta bantuan sosial tepat sasaran."
    ),
]

HOAX_SAMPLES = [
    (
        "GEGER!! Video Bukti Rahasia Ijazah Palsu Dibongkar Akun Facebook Viral Hari Ini",
        "Beredar foto dan video unggahan akun facebook yang mengklaim bukti rahasia terbongkar malam ini, "
        "katanya seluruh pejabat panik dan meminta rakyat segera menyebarkan tautan artikel ini ke semua "
        "grup whatsapp sebelum dihapus!"
    ),
    (
        "VIRAL!! Foto Surat Rahasia Presiden Resmikan Pembubaran Partai Malam Ini",
        "Beredar tangkapan layar foto dan unggahan di akun facebook serta kanal youtube yang mengklaim "
        "surat keputusan rahasia sudah ditandatangani diam-diam. Video amatir berdurasi pendek ini "
        "memicu kehebohan warganet dan disebut sengaja disembunyikan media."
    ),
    (
        "BREAKING NEWS!! Istana Gempar, Rekaman Video Pengakuan Mengejutkan Beredar Luas",
        "Sebuah akun facebook mengunggah video dan potongan foto yang diklaim sebagai rekaman rahasia "
        "pengunduran diri mendadak sejumlah menteri. Unggahan artikel provokatif tersebut telah dibagikan "
        "ribuan kali dengan narasi yang mengajak masyarakat segera turun ke jalan."
    ),
    (
        "WASPADA!! Kartu Suara Pemilu Sudah Tercoblos di Gudang Rahasia, Cek Fotonya",
        "Beredar foto tumpukan kotak suara di sebuah grup facebook dengan klaim bahwa jutaan surat suara "
        "telah dicoblos secara ilegal untuk memenangkan pasangan calon tertentu. Video pendek yang diunggah "
        "akun tidak dikenal ini ramai dibagikan tanpa sumber resmi."
    ),
    (
        "TERBONGKAR!! Akun Facebook Ungkap Dana Bantuan Tunai 50 Juta Khusus Pendukung",
        "Sebuah artikel dan tautan video viral beredar di media sosial mengklaim pemerintah membagikan "
        "dana bantuan tunai puluhan juta rupiah secara diam-diam menjelang pemilihan umum. Warganet "
        "diminta membagikan foto unggahan tersebut agar bisa mendaftar."
    ),
    (
        "HEBOH!! Beredar Video Pejabat Tertangkap Tangan Bawa Koper Uang Asing di Bandara",
        "Unggahan foto dan video pendek di akun facebook mengklaim aparat baru saja menangkap tokoh "
        "politik nasional membawa koper berisi uang asing. Narasi dalam unggahan tersebut menuduh media "
        "arus utama dibayar untuk menutupi peristiwa tersebut."
    ),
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

# --- INISIALISASI STATE & CALLBACK ACAK TANPA BERULANG ---
if "judul_input" not in st.session_state:
    st.session_state.judul_input = ""
if "isi_input" not in st.session_state:
    st.session_state.isi_input = ""
if "sample_info" not in st.session_state:
    st.session_state.sample_info = ""

def pick_sample(category: str):
    pool = FACT_SAMPLES if category == "fact" else HOAX_SAMPLES
    idx_key = f"last_{category}_idx"
    last_idx = st.session_state.get(idx_key, -1)
    candidates = [i for i in range(len(pool)) if i != last_idx]
    new_idx = random.choice(candidates)
    st.session_state[idx_key] = new_idx
    st.session_state.judul_input, st.session_state.isi_input = pool[new_idx]
    label_txt = "Berita Fakta" if category == "fact" else "Narasi Hoaks"
    st.session_state.sample_info = f"Menampilkan contoh **{label_txt} #{new_idx + 1}** dari {len(pool)} (klik lagi untuk ganti acak)."

def pick_random_blind():
    all_samples = [("fact", i, s) for i, s in enumerate(FACT_SAMPLES)] + [("hoax", i, s) for i, s in enumerate(HOAX_SAMPLES)]
    last_pair = st.session_state.get("last_blind_pair", None)
    candidates = [item for item in all_samples if (item[0], item[1]) != last_pair]
    cat, idx, sample = random.choice(candidates)
    st.session_state["last_blind_pair"] = (cat, idx)
    st.session_state.judul_input, st.session_state.isi_input = sample
    st.session_state.sample_info = "🎲 Contoh diacak bebas dari bank artikel — silakan klik **Analisis Teks** untuk menguji model!"

def clear_inputs():
    st.session_state.judul_input = ""
    st.session_state.isi_input = ""
    st.session_state.sample_info = ""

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

# --- TOMBOL CONTOH BERGANTI-GANTI (CALLBACK) ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.button("📰 Fakta (Acak)", on_click=pick_sample, args=("fact",), use_container_width=True)
with col2:
    st.button("⚠️ Hoaks (Acak)", on_click=pick_sample, args=("hoax",), use_container_width=True)
with col3:
    st.button("🎲 Acak Bebas", on_click=pick_random_blind, use_container_width=True)
with col4:
    st.button("🧹 Bersihkan", on_click=clear_inputs, use_container_width=True)

if st.session_state.sample_info:
    st.caption(st.session_state.sample_info)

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
                f'<p>Probabilitas Hoaks: <b>{prob_hoax*100:.2f}%</b> &nbsp;|&nbsp; Probabilitas Fakta: <b>{prob_fact*100:.2f}%</b></p>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-box-fact">'
                f'<h3>✅ Terindikasi Berita Jurnalistik Informatif (Fakta)</h3>'
                f'<p>Probabilitas Fakta: <b>{prob_fact*100:.2f}%</b> &nbsp;|&nbsp; Probabilitas Hoaks: <b>{prob_hoax*100:.2f}%</b></p>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.progress(prob_hoax, text=f"Skor Indikasi Provokatif / Hoaks: {prob_hoax*100:.1f}%")

        with st.expander("🔎 Lihat Hasil Preprocessing & Entity Masking (Transparansi Pipeline)"):
            st.code(cleaned if cleaned else "(Semua kata tersaring)", language="text")
            st.caption("Nama tokoh/partai politik disamarkan menjadi token `tokohpublik` untuk mencegah *keyword overfitting*.")