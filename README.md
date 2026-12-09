## INFORMASI PROYEK

**Judul Proyek:**  
Klasifikasi Teks Berita Provokatif (*Clickbait*) dan Disinformasi Politik Viral di Indonesia Menggunakan Pendekatan *Machine Learning* dan *Deep Learning*

**Nama Mahasiswa:**  
1. Dava Febri Wardana  
2. Kunni Sofa Rahmayani  

**NIM:**  
1. 244311039  
2. 244311046  

**Program Studi:** D4 Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science / Machine Learning  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.    
**Tahun Akademik:** 2026/2027 (Semester 5)  
**Link GitHub Repository:** https://github.com/davafw/id-political-disinformation-ml.git  
**Link Video Pembahasan:** [Menunggu Tahap Evaluasi Minggu 6]  
**SDG yang Dipilih:** SDG 16 – Perdamaian, Keadilan, dan Kelembagaan yang Tangguh  
**Target SDG yang Relevan:** Target 16.10 – Menjamin akses publik terhadap informasi dan melindungi kebebasan mendasar, sesuai dengan peraturan nasional dan kesepakatan internasional

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Perkembangan media online dan media sosial membuat informasi politik menyebar sangat cepat di Indonesia. Di sisi lain, isu politik yang viral dan berlarut-larut, seperti polemik keaslian ijazah tokoh publik atau perdebatan antar-tokoh di ruang publik, sering dimanfaatkan akun atau situs tidak bertanggung jawab. Mereka membuat judul dan narasi yang provokatif (*clickbait*) atau menyesatkan demi memancing emosi dan interaksi warganet. Akibatnya, pembaca kesulitan membedakan berita jurnalistik yang informatif dari teks yang bersifat provokatif atau disinformasi, sementara pemeriksaan manual tidak mampu mengimbangi volume dan kecepatan penyebarannya.

Pada domain *Natural Language Processing* (NLP), permasalahan ini dapat dirumuskan sebagai klasifikasi teks, yaitu mengenali pola bahasa yang membedakan kedua jenis teks tersebut. Tantangannya antara lain bahasa Indonesia yang informal, label yang rawan subjektif karena kebenaran pada konflik politik sulit diverifikasi secara mutlak, dan risiko model menghafal nama tokoh alih-alih pola kalimat provokatif. Penelitian NLP berbahasa Indonesia sudah berkembang, misalnya klasifikasi emosi pada data Twitter Indonesia (Saputri et al., 2018) dan penyediaan benchmark serta sumber daya pemahaman bahasa Indonesia melalui IndoNLU (Wilie et al., 2020). Keduanya menunjukkan bahwa teks berbahasa Indonesia dapat dimodelkan dengan pendekatan *machine learning* dan *deep learning*.

Proyek ini membandingkan tiga pendekatan (*Logistic Regression*, *Support Vector Machine (SVM)*, dan jaringan saraf sederhana *Neural Network* dengan *learned embeddings*) untuk mengklasifikasikan teks provokatif dan disinformasi politik. Hasilnya diharapkan bermanfaat sebagai alat bantu penyaringan awal bagi pembaca, pemeriksa fakta, atau moderator konten, serta sebagai bahan studi perbandingan model untuk penelitian selanjutnya. Proyek ini berkaitan dengan SDG 16 Target 16.10 karena membantu publik mengakses informasi yang andal (dijabarkan di Bab 2.2).

**Referensi:**
- Saputri, M. S., Mahendra, R., & Adriani, M. (2018). Emotion classification on Indonesian Twitter dataset. *Proceedings of the 2018 International Conference on Asian Language Processing (IALP)*, 90–95.
- Wilie, B., et al. (2020). IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding. *Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing (AACL-IJCNLP)*, 843–857.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 16 – Perdamaian, Keadilan, dan Kelembagaan yang Tangguh |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | Target 16.10 – Menjamin akses publik terhadap informasi dan melindungi kebebasan mendasar, sesuai dengan peraturan nasional dan kesepakatan internasional |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Isu politik viral yang berlarut-larut (misalnya polemik keaslian ijazah tokoh publik dan perdebatan antar-tokoh) sering dimanfaatkan akun atau situs tidak bertanggung jawab untuk membuat judul dan narasi manipulatif demi memancing emosi warganet. Yang terdampak adalah masyarakat pembaca berita online, yang sulit membedakan informasi akurat dari narasi provokatif, serta institusi dan tokoh publik yang menjadi sasaran disinformasi. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Volume berita dan unggahan viral terlalu besar untuk diperiksa manual. Klasifikasi teks biner (`0` = berita jurnalistik informatif, `1` = provokatif/disinformasi) dapat menyaring teks secara otomatis berdasarkan pola bahasanya. Model membantu proses penyaringan awal sebelum verifikasi oleh manusia (pemeriksa fakta atau moderator). |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | Kontribusi tidak langsung: model menandai teks yang berpotensi menyesatkan sehingga publik lebih mudah mengakses informasi yang andal (Target 16.10). Indikatornya adalah kemampuan model mendeteksi teks provokatif, diukur dengan *accuracy*, *precision*, *recall*, dan *F1-score* pada data uji. Proyek ini berupa prototipe penelitian, belum sistem yang dipakai langsung oleh publik. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | (1) *Label noise*: pelabelan berita politik rawan bias manusia atau institusi karena kebenaran mutlak sulit diverifikasi. (2) *Overfitting* nama tokoh: model berisiko menghafal nama tokoh sebagai penanda hoaks, sehingga perlu regularisasi dan pemilihan fitur yang berfokus pada pola kalimat provokatif. (3) Salah prediksi: *false positive* dapat membungkam berita sah (bertentangan dengan kebebasan informasi), sedangkan *false negative* meloloskan disinformasi. Karena itu keluaran model dipakai sebagai alat bantu, bukan penentu akhir. (4) Privasi: hanya memakai dataset publik tanpa data pribadi pengguna. |

**Sumber ide:** Ide berasal dari isu nasional, yaitu maraknya polemik politik viral di Indonesia yang berlarut-larut, seperti perdebatan keaslian ijazah tokoh publik dan adu argumen antar-tokoh di ruang publik. Isu semacam ini sering dimanfaatkan akun atau situs tidak bertanggung jawab untuk membuat judul dan narasi provokatif demi memancing emosi dan interaksi warganet. Dari pengamatan terhadap fenomena tersebut, kami tertarik membangun model yang dapat mengenali pola bahasa provokatif secara otomatis.

### 2.3 Ringkasan Alur Lifecycle Proyek

Pada tahap **L**, kami merumuskan masalah sebagai klasifikasi biner teks (`0` = berita jurnalistik informatif dari CNN Indonesia, Kompas, dan Tempo; `1` = teks provokatif/disinformasi dari TurnBackHoax) menggunakan dataset berlabel dari Kaggle, lalu membersihkan teks dan membagi data menjadi *train* (60%), *validation* (20%), dan *test* (20%) tanpa kebocoran informasi (*data leakage*). Pada tahap **M**, kami merancang tiga model bertahap: *Logistic Regression* dengan *Bag-of-Words*/TF-IDF sebagai *baseline*, *Support Vector Machine (SVM)* sebagai model *advanced*, dan *Neural Network* sederhana (*Embedding + GlobalAveragePooling1D + 2 Dense Hidden Layers*) sebagai model *deep learning*. Pada tahap **O**, model dilatih dengan fungsi kerugian *binary cross-entropy* (serta *hinge loss* pada SVM), penyetelan *hyperparameter*, serta kontrol *overfitting* menggunakan regularisasi dan *early stopping*. Pada tahap **P**, ketiga model dievaluasi satu kali pada *test set* menggunakan *accuracy, precision, recall,* dan *F1-score*, dengan rencana iterasi kembali ke tahap **L** dan **O** jika ditemukan ketergantungan berlebih pada kata kunci tertentu.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
1. Volume berita dan unggahan terkait isu politik viral di Indonesia sangat besar dan menyebar cepat, sehingga diperlukan model klasifikasi teks biner otomatis yang mampu membedakan antara berita jurnalistik informatif (`0`) dan teks provokatif/disinformasi (`1`) dengan *accuracy*, *precision*, *recall*, serta *F1-score* yang tinggi.
2. Teks berita politik mengandung *noise* bahasa informal, tag penanda media, serta risiko *keyword overfitting* (model menghafal nama tokoh atau institusi tertentu sebagai penanda hoaks), sehingga diperlukan proses *text preprocessing*, penyamaran entitas nama tokoh (*entity masking*), dan pembagian data yang bebas dari *data leakage*.
3. Representasi fitur sederhana seperti *Bag-of-Words*/TF-IDF tidak mempelajari representasi semantik kata secara otomatis, sehingga diperlukan perbandingan sistematis antara model *baseline* linear (*Logistic Regression*), model *advanced* non-linear (*Kernel SVM – RBF*), dan model *deep learning* dengan *learned embeddings* (*Neural Network*) untuk menemukan arsitektur dengan generalisasi terbaik.

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | **Supervised Learning – Klasifikasi Biner**. Memprediksi label kategori diskret $Y \in \{0, 1\}$ pada teks berita/unggahan politik, di mana `0` = berita jurnalistik informatif dan `1` = teks provokatif (*clickbait*) / disinformasi. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | **Saat Pelatihan (Loss Function):** Meminimalkan *Binary Cross-Entropy Loss* (pada Logistic Regression dan Neural Network) serta *Hinge Loss* dengan regularisasi margin (pada SVM).<br>**Saat Penilaian (Metrik Evaluasi):** *F1-Score* (metrik utama penyeimbang *Precision* dan *Recall*), *Accuracy*, dan *ROC-AUC* pada *test set* agar seimbang dalam menekan *false positive* (berita sah yang salah dilabeli provokatif) dan *false negative* (disinformasi yang lolos). |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | **Sumber:** Kaggle (*Indonesian Fact and Hoax Political News Dataset* — 4 file versi *cleaned*: CNN, Kompas, Tempo, dan TurnBackHoax) berjumlah **31.353 baris mentah** dan **30.909 baris bersih** pasca-*preprocessing*.<br>**Jenis Data:** Data Teks (*Text*).<br>**Asumsi Data:** Data diasumsikan *independent and identically distributed* (i.i.d.) antara *training set* (60%), *validation set* (20%), dan *test set* (20%) melalui pengacakan berstratifikasi (*stratified split*, `random_state=42`). Seluruh transformasi fitur (`fit_transform` / `fit_on_texts`) hanya dipelajari dari *training set* untuk mencegah *data leakage*. |

### 3.3 Goals
1. Menghasilkan *pipeline* pengolahan data teks berbahasa Indonesia yang bersih, bebas *data leakage*, dan dilengkapi mekanisme penyamaran kata kunci nama tokoh untuk meminimalkan bias *overfitting*.
2. Membangun, melatih, dan mengukur performa tiga pendekatan model (*Baseline Logistic Regression*, *Advanced Kernel SVM – RBF*, dan *Deep Learning Neural Network: Embedding + GlobalAveragePooling1D + 2 Dense Hidden Layers*) dengan target capaian *Accuracy* dan *F1-Score* $> 80\%$ pada *test set*.
3. Menentukan model terbaik berdasarkan analisis perbandingan metrik evaluasi (*Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC-AUC*), waktu komputasi pelatihan, dan ketahanan terhadap *overfitting* pada data baru.
4. Menghasilkan prototipe penyaringan awal (*early screening*) teks provokatif/disinformasi yang *reproducible* di GitHub untuk mendukung **SDG 16 Target 16.10** dalam membantu publik mengakses informasi yang andal tanpa melanggar kebebasan informasi.

### 3.4 Solution Approach  **[M]**

#### **Model 1 – Baseline Model**
- **Model yang Dipilih:** **Logistic Regression** dengan representasi fitur *Bag-of-Words* / TF-IDF.
- **Alasan Pemilihan:** *Logistic Regression* merupakan model linear parametrik yang cepat dilatih, hemat data, dan mudah ditafsirkan melalui bobot koefisien tiap kata. Model ini berfungsi sebagai tolok ukur (*baseline*) yang jujur sebelum kompleksitas dinaikkan.

#### **Model 2 – Advanced / ML Model**
- **Model yang Dipilih:** **Support Vector Machine (Kernel SVM – RBF)**.
- **Alasan Pemilihan:** Berbeda dengan *Logistic Regression*, SVM mencari bidang pembatas keputusan (*decision boundary*) dengan jarak (*margin*) paling optimal di antara kelas teks valid (`0`) dan hoaks (`1`). SVM sangat tangguh untuk fitur teks berdimensi tinggi (*sparse TF-IDF*) dan mampu membentuk batas keputusan non-linear melalui penggunaan *kernel* RBF.

#### **Model 3 – Deep Learning Model (WAJIB)**
- **Model yang Dipilih:** **Kategori C (Text Data) – Neural Network Sederhana (`Embedding + GlobalAveragePooling1D + 2 Dense Hidden Layers + Dropout`)**.
- **Alasan Pemilihan:** Menggunakan konsep dasar *Neural Network* yang dipelajari di perkuliahan, arsitektur ini menggabungkan lapisan *Embedding* (*learned vector embeddings*) dengan dua *hidden layers* (`Dense` beraktivasi ReLU) dan regularisasi `Dropout` untuk mencegah *overfitting*. Model dilatih minimal 10 *epochs* pada tahap optimasi (Minggu 5) lengkap dengan pencatatan waktu *training*, kurva *loss* dan *accuracy* per *epoch*, serta evaluasi akhir pada *test set*.

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
Tuliskan 2–4 pernyataan masalah yang jelas dan spesifik.

**Contoh (universal):**
1. Model perlu mampu memprediksi nilai target dengan akurasi tinggi
2. Sistem harus dapat mengidentifikasi pola pada citra secara otomatis
3. Dataset memiliki noise sehingga perlu preprocessing yang tepat
4. Dibutuhkan model deep learning yang mampu belajar representasi fitur kompleks

1. Volume berita dan unggahan terkait isu politik viral di Indonesia sangat besar dan menyebar cepat, sehingga diperlukan model klasifikasi teks biner otomatis yang mampu membedakan antara berita jurnalistik informatif (`0`) dan teks provokatif/disinformasi (`1`) dengan akurasi, *precision*, serta *recall* yang tinggi[cite: 14, 15, 49].
2. Teks berita politik mengandung *noise* bahasa informal serta risiko *keyword overfitting* (model menghafal nama tokoh atau institusi tertentu sebagai penanda hoaks), sehingga diperlukan proses *text preprocessing*, penyamaran entitas nama tokoh (*entity masking*), dan pembagian data yang bebas dari *data leakage*[cite: 17, 26, 32, 49].
3. Representasi fitur sederhana seperti *Bag-of-Words* mengabaikan urutan dan konteks kata dalam kalimat, sehingga diperlukan perbandingan sistematis antara model *baseline* linear, model *advanced* berbasis pohon keputusan (*Decision Tree/Random Forest*), dan model *deep learning* dengan *learned embeddings* untuk menemukan arsitektur dengan generalisasi terbaik[cite: 18, 29, 30, 45, 49].

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | [Supervised Learning – **Klasifikasi Biner**[cite: 12, 14]. Memprediksi label kategori diskret $Y \in \{0, 1\}$ pada teks berita/unggahan politik, di mana `0` = berita jurnalistik informatif dan `1` = teks provokatif (*clickbait*) / disinformasi[cite: 9, 14].] |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | [Saat Pelatihan (Loss Function): Meminimalkan *Binary Cross-Entropy Loss* untuk mengukur kesalahan prediksi probabilitas model pada setiap sampel[cite: 14, 15].<br>**Saat Penilaian (Metrik Evaluasi):** *Accuracy*, *Precision*, *Recall*, dan *F1-Score* pada *test set* untuk memastikan model tidak hanya akurat secara keseluruhan, tetapi juga seimbang dalam menekan *false positive* (berita sah yang salah dilabeli provokatif) dan *false negative* (disinformasi yang lolos)[cite: 14, 15, 49].] |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | [*Sumber:** Kaggle (*Indonesian Fact and Hoax Political News Dataset* / *TurnBackHoax & Clickbait Dataset*) yang berjumlah $\pm 5.000 - 15.000$ baris teks berbahasa Indonesia[cite: 1, 16, 49].<br>**Jenis Data:** Data Teks (*Text*)[cite: 1, 29, 49].<br>**Asumsi Data:** Data diasumsikan *independent and identically distributed* (i.i.d.) antara *training set* (~60%), *validation set* (~20%), dan *test set* (~20%) melalui pengacakan berstratifikasi (*stratified split*, `random_state=42`)[cite: 18, 20, 21, 49]. Seluruh transformasi fitur (`fit_transform`) hanya dipelajari dari *training set* untuk mencegah *data leakage*.] |

### 3.3 Goals

Tujuan harus spesifik, terukur, dan selaras dengan problem statement.
**Contoh tujuan:**
1. Membangun model ML untuk memprediksi variabel target dengan akurasi > 80%
2. Mengukur performa tiga pendekatan model (baseline, advanced, deep learning)
3. Menentukan model terbaik berdasarkan metrik evaluasi yang relevan
4. Menghasilkan sistem yang dapat bekerja secara reproducible

> Sertakan minimal satu goal yang menunjukkan kontribusi terhadap target SDG yang dipilih (Bab 2.2).

1. Menghasilkan *pipeline* pengolahan data teks berbahasa Indonesia yang bersih, bebas *data leakage*, dan dilengkapi mekanisme penyamaran kata kunci nama tokoh untuk meminimalkan bias *overfitting*[cite: 17, 26, 32, 49].
2. Membangun, melatih, dan mengukur performa tiga pendekatan model (*Baseline Logistic Regression*, *Advanced Random Forest*, dan *Deep Learning Embedding + Dense/LSTM*) dengan target capaian *Accuracy* dan *F1-Score* $> 80\%$ pada *test set*[cite: 45, 49].
3. Menentukan model terbaik berdasarkan analisis perbandingan metrik evaluasi (*Accuracy*, *Precision*, *Recall*, *F1-Score*), waktu komputasi pelatihan, dan ketahanan terhadap *overfitting* pada data baru[cite: 15, 18, 41, 49].
4. Menghasilkan prototipe penyaringan awal (*early screening*) teks provokatif/disinformasi yang *reproducible* di GitHub untuk mendukung **SDG 16 Target 16.10** dalam membantu publik mengakses informasi yang andal tanpa melanggar kebebasan informasi[cite: 1, 49].

### 3.4 Solution Approach  **[M]**

#### **Model 1 – Baseline Model**
- **Model yang Dipilih:** **Logistic Regression** dengan representasi fitur *Bag-of-Words* / TF-IDF.
- **Alasan Pemilihan:** *Logistic Regression* merupakan model linear parametrik yang cepat dilatih, hemat data, dan mudah ditafsirkan melalui bobot koefisien tiap kata. Model ini berfungsi sebagai tolok ukur (*baseline*) yang jujur sebelum kompleksitas dinaikkan.

#### **Model 2 – Advanced / ML Model**
- **Model yang Dipilih:** **Support Vector Machine (SVM)**.
- **Alasan Pemilihan:** Berbeda dengan *Logistic Regression*, SVM mencari bidang pembatas keputusan (*decision boundary*) dengan jarak (*margin*) paling optimal di antara kelas teks valid (`0`) dan hoaks (`1`). SVM sangat tangguh untuk fitur teks berdimensi tinggi dan mampu membentuk batas keputusan non-linear melalui penggunaan *kernel*.

#### **Model 3 – Deep Learning Model**
- **Model yang Dipilih:** **Kategori C (Text Data) – Neural Network Sederhana (`Embedding + GlobalAveragePooling1D + 2 Dense Hidden Layers + Dropout`)**.
- **Alasan Pemilihan:** Menggunakan konsep dasar *Neural Network* yang dipelajari di perkuliahan, arsitektur ini menggabungkan lapisan *Embedding* (*learned vector embeddings*) dengan dua *hidden layers* (`Dense` beraktivasi ReLU) dan regularisasi `Dropout` untuk mencegah *overfitting*. Model dilatih minimal 10 *epochs* lengkap dengan pencatatan waktu *training*, kurva *loss* dan *accuracy* per *epoch*, serta evaluasi akhir pada *test set*.
---

## 4. DATA UNDERSTANDING  **[L]**

### 4.1 Informasi Dataset
**Sumber Dataset:**  
Kaggle — *Indonesian Fact and Hoax Political News* (`https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news`), menggunakan 4 file pada direktori versi *Cleaned*:
- `dataset_cnn_10k_cleaned.xlsx` (9.630 baris, 9 kolom — 9,02 MB)
- `dataset_kompas_4k_cleaned.xlsx` (4.750 baris, 9 kolom — 4,35 MB)
- `dataset_tempo_6k_cleaned.xlsx` (6.592 baris, 9 kolom — 6,30 MB)
- `dataset_turnbackhoax_10_cleaned.xlsx` (10.381 baris, 11 kolom — 12,34 MB)

**Deskripsi Dataset:**
- **Jumlah baris (rows):** 31.353 artikel berita politik
- **Jumlah kolom (columns/features):** 6 kolom hasil standarisasi (`source`, `title`, `body`, `label`, `raw_text`, `word_count`)
- **Tipe data:** Data Teks (*Text*) dengan label klasifikasi biner
- **Ukuran dataset:** 32,01 MB (total gabungan 4 file Excel)
- **Format file:** Excel (`.xlsx`) yang digabung menjadi `.csv`

### 4.2 Deskripsi Fitur

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| `source` | String / Categorical | Nama portal media sumber artikel | `"cnn_10k"`, `"kompas_4k"`, `"tempo_6k"`, `"turnbackhoax_10"` |
| `title` | String (Text) | Judul artikel berita atau klaim viral | `"Anies di Milad BKMT: Pengajian Menghasilkan..."` |
| `body` | String (Text) | Isi narasi utama berita yang diambil dari kolom `text_new` / `Clean Narasi` | `"Komisi Pemilihan Umum menyatakan..."` |
| `raw_text` | String (Text) | Gabungan fitur `title` dan `body` sebelum pembersihan | `"Anies di Milad BKMT: Pengajian..."` |
| `word_count` | Integer | Jumlah kata per artikel pada teks mentah (untuk deteksi outlier) | `271`, `292`, `195` |
| `label` | Integer (Binary Target) | Variabel target (*ground truth*): `0` = Fakta/Berita Jurnalistik Valid (CNN, Kompas, Tempo), `1` = Hoaks/Disinformasi Provokatif (TurnBackHoax) | `0`, `1` |

### 4.3 Kondisi Data
Berdasarkan hasil pemeriksaan awal (*data inspection*) pada `notebooks/01_learning_problem_eda.ipynb` dan `notebooks/02_data_preparation.ipynb`:
- **Missing Values:** Ditemukan sebanyak 21 baris kosong/bernilai `NaN` (0,07% dari total 31.353 baris) pada kolom teks/judul.
- **Duplicate Data:** Ditemukan sebanyak 14 baris artikel (0,04%) dengan isi teks mentah yang identik persis, serta tambahan duplikat setelah normalisasi teks.
- **Outliers:** Terdapat 409 baris artikel (1,30%) yang terlalu pendek ($< 5$ kata setelah pembersihan) atau terdeteksi duplikat pasca-cleaning, serta sejumlah artikel yang sangat panjang ($> 1.000$ kata) pada distribusi `word_count`.
- **Imbalanced Data:** Distribusi kelas pada data mentah bersifat tidak seimbang (*imbalanced*), dengan proporsi kelas `0` (Fakta) sebanyak 20.972 baris (66,89%) dan kelas `1` (Hoaks) sebanyak 10.381 baris (33,11%), atau sekitar rasio 2:1.
- **Noise:** Teks masih mengandung URL, tag HTML, angka, tanda baca berlebih, format tag kurung siku (`[SALAH]`, `[PENJELASAN]`), serta kata penanda sumber media seperti `"CNN Indonesia"`, `"Kompas.com"`, dan `"Tempo.co"`.
- **Data Quality Issues:** Adanya potensi *shortcut learning* jika tag nama media tidak dihapus (model hanya menghafal nama portal berita, bukan gaya bahasanya) serta potensi bias *overfitting* terhadap nama tokoh politik populer (seperti Anies, Prabowo, Jokowi, Ganjar, Roy Suryo).
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Dataset diasumsikan *independent and identically distributed* (i.i.d.) setelah diacak secara berstratifikasi (*stratified split*). Potensi *data leakage* terbesar muncul bila `TfidfVectorizer` atau `Tokenizer` di-*fit* pada keseluruhan dataset sebelum pemisahan; hal ini dimitigasi ketat dengan melakukan `fit_transform` **hanya pada *training set***.

### 4.4 Exploratory Data Analysis (EDA)

#### Visualisasi 1: Distribusi Kelas Target dan Sumber Media
![Distribusi Kelas](reports/figures/fig1_class_distribution.png)

**Insight:**  
Jumlah artikel kelas `0` (Fakta) secara signifikan lebih besar dibandingkan kelas `1` (Hoaks) karena kelas `0` merupakan gabungan dari tiga portal berita nasional (CNN Indonesia, Kompas, Tempo), sedangkan kelas `1` berasal dari TurnBackHoax. Kondisi *imbalanced* ini mengonfirmasi bahwa evaluasi model tidak boleh hanya mengandalkan *Accuracy*, melainkan wajib memakai *Precision*, *Recall*, dan *F1-Score*, serta memerlukan penanganan bobot kelas (*class weights*) pada data latih.

#### Visualisasi 2: Distribusi Jumlah Kata dan Deteksi Outlier
![Distribusi Panjang Kata](reports/figures/fig2_word_count_distribution.png)

**Insight:**  
Distribusi panjang kata cenderung miring ke kanan (*right-skewed*), di mana rentang Median–Q3 keseluruhan dataset berada pada **184–276 kata** (dengan nilai minimum 2 kata dan maksimum 4.178 kata). Jika dibandingkan per kelas, artikel berita valid (`0`) memiliki panjang yang jauh lebih stabil dan terstruktur dengan median **227 kata** (Q1–Q3: 134–298 kata), sedangkan teks hoaks/provokatif (`1`) jauh lebih singkat dengan median hanya **26 kata** (Q1–Q3: 12–116 kata) karena didominasi narasi klaim pendek yang viral. Selain itu, ditemukan *outlier* ekstrem berupa teks yang terlalu pendek ($< 5$ kata, minimum 2 kata) sehingga layak dihapus pada tahap *Data Cleaning*, sementara panjang mayoritas teks setelah penghapusan *stopwords* menjadi dasar penetapan panjang *padding* (`maxlen=150`) untuk model *Neural Network*.

#### Visualisasi 3: WordCloud Teks Mentah Kelas Fakta vs Hoaks
![WordCloud Teks Mentah](reports/figures/fig3_wordcloud_raw.png)

**Insight:**  
Pada teks mentah sebelum dibersihkan, kata-kata seperti nama media/kota (`jakarta`, `cnn`, `kompas`, `tempo`) dan format periksa fakta (`salah`, `penjelasan`, `narasi`) serta nama tokoh politik mendominasi tampilan *WordCloud*. Temuan ini sangat penting: jika dibiarkan, model akan mengalami *overfitting* dengan menghafal nama portal atau nama tokoh, bukan pola kalimat provokatifnya. Oleh sebab itu, kata-kata penanda media wajib dibuang dan nama tokoh disamarkan pada tahap *Data Preparation*.

---

## 5. DATA PREPARATION  **[L]**

### 5.1 Data Cleaning
Langkah pembersihan data yang telah dijalankan pada `notebooks/02_data_preparation.ipynb`:
1. **Penghapusan *Missing Values*:** Membuang 21 baris yang memiliki teks/label kosong sehingga tersisa 31.332 baris.
2. **Penghapusan Duplikat:** Menghapus 14 artikel duplikat persis sebelum *splitting* (tersisa 31.318 baris) agar artikel yang sama tidak muncul sekaligus di *train set* dan *test set* (mencegah *data leakage*).
3. **Penghapusan *Noise* & Tag Identitas Media:** Menghapus URL, tag HTML, angka, tanda baca, tag kurung siku (`[SALAH]`, `[HOAKS]`), serta kata penanda portal berita (`cnn indonesia`, `kompas`, `tempo`, `turnbackhoax`, `mafindo`, `jakarta`, `baca juga`).
4. **Penanganan *Outlier* Teks Pendek & Duplikat Pasca-Cleaning:** Menghapus 409 baris yang menyisakan $< 5$ kata setelah pembersihan atau terdeteksi duplikat setelah normalisasi, sehingga menyisakan **30.909 baris data bersih** (Kelas `0`: 20.949 baris / 67,78%; Kelas `1`: 9.960 baris / 32,22%).

### 5.2 Feature Engineering
1. **Penggabungan Judul dan Narasi (`raw_text`):** Menggabungkan kolom `title` dan `body` karena pola *clickbait*/provokatif paling kuat muncul di judul, sementara konteks kalimat berada di isi berita.
2. **Penyamaran Entitas Tokoh Politik (*Entity Masking*):** Menyamarkan nama-nama tokoh dan partai/instansi politik yang sering muncul (seperti `jokowi`, `prabowo`, `anies`, `ganjar`, `gibran`, `megawati`, `roy suryo`, `mahfud`, `ugm`, `pdip`, `gerindra`, `golkar`, `nasdem`) menjadi token netral `tokohpublik` (terbukti pada output cleaning: `"Anies di Milad BKMT..."` menjadi `"tokohpublik milad bkmt..."`). Tujuannya memaksa model mempelajari **pola struktur kalimat provokatif**, bukan menghafal nama tokoh tertentu (mitigasi risiko etika Bab 2.2).
3. **Ekstraksi Fitur N-Gram (Unigram & Bigram):** Pada TF-IDF digunakan `ngram_range=(1, 2)` untuk menangkap frasa dua kata yang bermakna.

### 5.3 Data Transformation
Karena data bertipe teks, dilakukan transformasi menjadi representasi vektor angka sesuai kebutuhan masing-masing keluarga model:
1. **Normalisasi Teks:** *Lowercasing* (menyeragamkan huruf kecil) dan penghapusan *stop words* Bahasa Indonesia serta kata dengan panjang $\le 2$ huruf menggunakan daftar *stopwords* NLTK Bahasa Indonesia.
2. **TF-IDF Vectorization (Untuk Model 1 Logistic Regression & Model 2 SVM):** Mengubah teks menjadi matriks bobot frekuensi kata berdimensi `10.000` fitur (`max_features=10000`, `ngram_range=(1, 2)`, `min_df=3`). **`fit_transform` hanya dijalankan pada `X_train`**, menghasilkan matriks `(18545, 10000)`, sementara `X_val` `(6182, 10000)` dan `X_test` `(6182, 10000)` hanya dikenakan `transform`.
3. **Tokenization & Sequence Padding (Untuk Model 3 Neural Network):** Mengubah teks menjadi barisan indeks bilangan bulat (`VOCAB_SIZE = 10000`, `oov_token="<OOV>"`) dan menyamakan panjang seluruh input menjadi `MAX_LEN = 150` token dengan *post-padding* (`(18545, 150)` untuk train, `(6182, 150)` untuk val dan test). **`fit_on_texts` hanya dijalankan pada `X_train`**.

### 5.4 Data Splitting
Data diacak dan dibagi menggunakan **Stratified Split** (`random_state=42`) untuk menjaga proporsi kelas Fakta (`0`) dan Hoaks (`1`) tetap identik pada setiap bagian:

```text
- Training set   : 60% (18.545 samples — Fakta: 12.569 [67,78%], Hoaks: 5.976 [32,22%])
- Validation set : 20% ( 6.182 samples — Fakta:  4.190 [67,78%], Hoaks: 1.992 [32,22%])
- Test set       : 20% ( 6.182 samples — Fakta:  4.190 [67,78%], Hoaks: 1.992 [32,22%])
```

- **Alasan:** Pembagian 60/20/20 memisahkan peran data latih (mencari parameter), data validasi (menyetel *hyperparameter* dan mendiagnosis *overfitting* pada Minggu 3–5), dan data uji (*test set* yang disimpan terpisah di `data/processed/` dan **hanya dipakai satu kali** pada evaluasi akhir Minggu 6).

### 5.5 Data Balancing
Distribusi kelas pada data bersih bersifat *mild imbalance* dengan rasio **Fakta : Hoaks = 67,78% : 32,22%** ($\approx 2,1 : 1$). Kami sengaja tidak memaksakan rasio baris fisik menjadi 50% : 50% menggunakan *undersampling* (karena akan membuang lebih dari 10.900 artikel berita valid) maupun *oversampling*/SMOTE (karena berisiko *overfitting* dan memperberat komputasi SVM pada matriks 10.000 dimensi). Sebagai gantinya, diterapkan **Class Weights (`balanced`)** yang dihitung **hanya dari distribusi label data latih (`y_train`)** menggunakan `compute_class_weight`:
- Bobot Kelas `0` (Fakta): `0.7377` $\rightarrow$ total kontribusi *loss*: $12.569 \times 0,7377 \approx 9.272$ (**50%**)
- Bobot Kelas `1` (Hoaks): `1.5516` $\rightarrow$ total kontribusi *loss*: $5.976 \times 1,5516 \approx 9.272$ (**50%**)

**Alasan:** Dengan *class weights*, kontribusi penalti kedua kelas di dalam fungsi *loss* saat pelatihan menjadi seimbang tepat **50% : 50%** tanpa mengubah distribusi alami *validation set* maupun *test set*, sehingga evaluasi tetap jujur mencerminkan proporsi dunia nyata.

### 5.6 Ringkasan Data Preparation (Apa – Mengapa – Bagaimana)

| Tahap | Apa yang Dilakukan | Mengapa Penting | Bagaimana Implementasinya |
| :--- | :--- | :--- | :--- |
| **1. Data Cleaning** | Menghapus 21 *missing values*, 14 duplikat awal, URL, angka, tanda baca, tag media (`CNN`, `Kompas`, `Tempo`, `[SALAH]`), serta 409 teks $< 5$ kata/duplikat pasca-cleaning. | Mencegah *shortcut learning* (model menghafal nama portal berita) dan mencegah duplikasi teks bocor ke *test set*. | `dropna()`, `drop_duplicates()`, dan fungsi `re.sub()` berbasis *regular expression* di Python. |
| **2. Entity Masking** | Menyamarkan nama tokoh dan instansi politik populer menjadi token `tokohpublik`. | Mencegah *keyword overfitting* terhadap figur politik tertentu sesuai prinsip etika (Bab 2.2). | Substitusi pola *regex* pada daftar entitas politik sebelum tokenisasi. |
| **3. Stopword Removal** | Membuang kata hubung/umum Bahasa Indonesia dan kata $\le 2$ karakter. | Memperkecil ukuran kosakata dan membuang derau kata yang muncul merata di kedua kelas. | Filtrasi token menggunakan `nltk.corpus.stopwords.words('indonesian')`. |
| **4. Stratified Splitting** | Membagi 30.909 dataset bersih menjadi 60% Train (18.545), 20% Val (6.182), dan 20% Test (6.182) dengan `random_state=42`. | Mengukur kemampuan generalisasi secara jujur dengan proporsi kelas seragam (32,22% hoaks) dan hasil yang *reproducible*. | Dua kali pemanggilan `train_test_split(..., stratify=y, random_state=42)`. |
| **5. Feature Transformation** | Mengubah teks menjadi vektor TF-IDF berdimensi 10.000 (Model 1 & 2) dan *padded sequences* panjang 150 (Model 3). | Model ML/DL hanya memproses angka; memisahkan `fit` dan `transform` mencegah *data leakage*. | `TfidfVectorizer.fit_transform(X_train)` + `.transform(X_val/X_test)`; `Tokenizer.fit_on_texts(X_train)` + `pad_sequences(maxlen=150)`. |
| **6. Data Balancing** | Menghitung bobot penalti kelas (`0: 0.7377`, `1: 1.5516`) khusus dari `y_train`. | Mengatasi ketimpangan kelas (~2,1:1) agar *Recall* kelas Hoaks tidak rendah, tanpa mencemari distribusi *val/test*. | `compute_class_weight('balanced', y=y_train)` disimpan ke `class_weights.json`. |
---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Logistic Regression  
**Teori Singkat:**  
Logistic Regression adalah algoritma klasifikasi *supervised learning* yang menghitung kombinasi linear dari seluruh fitur input ($z = w \cdot x + b$), lalu memetakannya ke dalam rentang probabilitas $0$ sampai $1$ menggunakan fungsi aktivasi sigmoid ($\sigma(z) = \frac{1}{1 + e^{-z}}$). Jika probabilitas melewati ambang batas (*threshold*) $0.5$, teks diklasifikasikan ke kelas `1` (Hoaks/Provokatif), dan jika di bawahnya ke kelas `0` (Fakta/Informatif).  

**Alasan Pemilihan:**  
Karakteristik dataset kami adalah data teks berbahasa Indonesia yang telah diubah menjadi matriks TF-IDF berdimensi sangat tinggi ($10.000$ fitur unigram & bigram) dan bersifat renggang (*sparse*, mayoritas bernilai nol). Logistic Regression sangat cocok sebagai *baseline* pada data teks *sparse* karena komputasinya sangat cepat, tidak mudah mengalami *overfitting* pada dimensi tinggi berkat regularisasi L2, serta mudah diinterpretasikan melalui bobot koefisien tiap kata untuk memeriksa apakah model benar-benar belajar pola bahasa provokatif atau justru menghafal derau.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Model linear parametrik (jumlah parameter tetap sesuai jumlah fitur TF-IDF, yakni $10.000$ bobot + $1$ bias).
- **Hypothesis space:** Himpunan seluruh bidang datar pemisah (*hyperplane* linear) $w \cdot x + b = 0$ pada ruang fitur TF-IDF 10.000 dimensi beserta seluruh kombinasi bobot $w \in \mathbb{R}^{10000}$ dan intersep $b \in \mathbb{R}$.
- **Inductive bias / asumsi:** Mengasumsikan kelas berita fakta (`0`) dan hoaks/provokatif (`1`) dapat dipisahkan secara linear (*linearly separable*), serta kontribusi setiap kata/frasa (unigram & bigram) terhadap log-peluang kelas bersifat aditif (saling menjumlahkan secara independen tanpa interaksi non-linear antar-fitur yang kompleks).
- **Implikasi terhadap dataset Anda:** Asumsi ini cukup efektif sebagai tolok ukur awal karena banyak kata kunci provokatif memang punya kontribusi langsung terhadap kelas hoaks, namun batas linear memiliki keterbatasan ketika makna kalimat bergantung pada kombinasi interaksi kata yang rumit atau kalimat sarkasme.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.linear_model import LogisticRegression

model_baseline = LogisticRegression(
    C=1.0,
    penalty='l2',
    solver='lbfgs',
    max_iter=1000,
    class_weight='balanced',
    random_state=42
)
model_baseline.fit(X_train_tfidf, y_train)
y_val_pred = model_baseline.predict(X_val_tfidf)
```
*(Implementasi lengkap terdapat pada `notebooks/03_model_design_baseline_ml.ipynb`)*

#### 6.1.4 Optimization: Objective, Hyperparameter Tuning & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** *Binary Cross-Entropy Loss* (*log-loss*) ditambah hukuman regularisasi **L2** untuk menjaga bobot kata tetap kecil dan mencegah *overfitting* pada kosakata yang jarang muncul.

**Parameter Awal (Minggu 3):**
```text
- C (inverse regularization strength): 1.0
- penalty                            : 'l2'
- solver                             : 'lbfgs'
- max_iter                           : 1000
- class_weight                       : 'balanced'
- random_state                       : 42
```

**Hyperparameter Tuning (`notebooks/04_tuning_baseline_ml.ipynb`):**
- **Metode:** `GridSearchCV` dibungkus dalam `Pipeline(TfidfVectorizer -> LogisticRegression)` agar ekstraksi TF-IDF di-`fit` ulang secara independen di setiap *fold* (bebas *data leakage*).
- **Search space:** `C: [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]` dan `solver: ['lbfgs', 'liblinear']` (total 14 kombinasi, 70 *fits*).
- **Skema validasi:** 5-Fold `StratifiedKFold` (`random_state=42`) pada *training set* (`18.545` baris) dengan `scoring='f1'`, lalu dievaluasi pada *validation set* (`6.182` baris).
- **Best parameters:** `{'clf__C': 10.0, 'clf__solver': 'lbfgs'}`
- **Skor validasi sebelum vs sesudah tuning:**
  - *Sebelum tuning* (`C=1.0, solver='lbfgs'`): Val Accuracy = `0.9767` | Val F1-Score = `0.9641`
  - *Sesudah tuning* (`C=10.0, solver='lbfgs'`): Val Accuracy = `0.9803` (`+0.36%`) | Val F1-Score = `0.9694` (`+0.53%`) | Best CV F1 = `0.9664` | Waktu tuning = `692.64` detik

#### 6.1.5 Hasil Model pada Validation Set  **[O → P]**

Perbandingan hasil Model 1 (*Logistic Regression*) sebelum dan sesudah tuning pada **Validation Set (`6.182` sampel: `4.190` Fakta, `1.992` Hoaks)** (*Test Set* tidak disentuh):
- **Baseline Awal (`C=1.0`):** Train Acc `0.9836` / Train F1 `0.9747` | Val Acc `0.9767` | Precision `0.9570` | Recall `0.9714` | F1-Score `0.9641` | ROC-AUC `0.9958` | Training Time `0.347` detik (`val_infer_time`: `0.0214` detik).
- **Baseline Tuned (`C=10.0`):** Train F1 `0.9966` (*Generalization Gap* F1: `0.0272`) | Val Acc `0.9803` | Precision `0.9689` | Recall `0.9699` | F1-Score `0.9694` | ROC-AUC `0.9970`.
- **Confusion Matrix Validation Set (Baseline Awal):** `4.103` True Negative, `87` False Positive, `57` False Negative, dan `1.935` True Positive.

![Confusion Matrix Validation Baseline](reports/figures/fig4_cm_val_baseline_logreg.png)

**Catatan Analisis Baseline:** 
Tuning menaikkan `Val F1-Score` sebesar `+0.53%` dan `Val Precision` sebesar `+1.19%` (menekan *false positive*), dengan catatan *generalization gap* sedikit melebar karena regularisasi lebih longgar (`C=10.0`). Selain itu, audit bobot koefisien kata pada `03_model_design_baseline_ml.ipynb` menemukan anomali berupa munculnya token `"nan"` (bobot `+11.7595`, berasal dari sel narasi kosong yang terkonversi menjadi string) dan kata `"hoax"` (`+4.1293`) di daftar fitur teratas—temuan penting ini dicatat sebagai dasar iterasi pembersihan fitur pada tahap evaluasi (Bab 7.5).

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Support Vector Machine (Kernel SVM — RBF) 

**Teori Singkat:**  
Support Vector Machine (SVM) adalah algoritma *supervised learning* yang mencari bidang pembatas keputusan (*decision boundary / hyperplane*) optimal dengan memaksimalkan jarak aman (*margin*) antara titik-titik data terdekat dari kelas `0` dan kelas `1` yang disebut *support vectors*. Dengan menggunakan *kernel trick* **Radial Basis Function (RBF)**, fitur teks dipetakan secara implisit ke ruang berdimensi lebih tinggi sehingga model mampu membentuk batas keputusan melengkung (*non-linear*).

**Alasan Pemilihan:**  
Dataset teks berita politik kami telah direpresentasikan menjadi matriks TF-IDF berdimensi tinggi ($10.000$ fitur unigram & bigram) yang bersifat renggang (*sparse*). Berbeda dengan pohon keputusan tunggal yang rentan *overfitting* pada ruang fitur teks *sparse*, SVM sangat efektif pada data berdimensi tinggi karena prinsip *maximum margin* menjaga kemampuan generalisasi, sementara *kernel* RBF memungkinkan penangkapan hubungan interaksi non-linear antar-frasa berita provokatif dan jurnalistik.

**Keunggulan:**
- Sangat tangguh pada data teks berdimensi tinggi (*high-dimensional sparse TF-IDF*).
- Prinsip *maximum margin* menghasilkan batas keputusan yang kokoh terhadap *noise* di sekitar perbatasan kelas.
- Mampu membentuk batas keputusan *non-linear* melalui *kernel* RBF.

**Kelemahan:**
- Waktu pelatihan jauh lebih lambat (`97,070` detik) dibandingkan model linear parametrik karena kompleksitas komputasi kernel pada $18.545$ sampel latih dan penyimpanan $5.846$ *support vectors*.
- Bobot fitur pada *kernel* RBF tidak dapat diinterpretasikan secara langsung per kata seperti koefisien Logistic Regression.
- Sensitif terhadap pemilihan *hyperparameter* `C` dan `gamma`.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Model berbasis margin non-parametrik (*Kernel Support Vector Machine* dengan kernel RBF; jumlah *support vectors* bergantung pada kompleksitas batas data latih, yakni $5.846$ *support vectors*).
- **Hypothesis space:** Himpunan seluruh fungsi pemisah non-linear halus dalam *Reproducing Kernel Hilbert Space* (RKHS) yang dibentuk dari kombinasi linear fungsi kemiripan Gaussian (RBF) terhadap *support vectors* pada *training set*.
- **Inductive bias / asumsi:** Mengasumsikan bahwa batas pemisah terbaik antar-kelas adalah bidang dengan *margin* (jarak aman) paling lebar, serta dokumen teks yang memiliki kemiripan vektor TF-IDF (jarak Euclidean berdekatan) cenderung berasal dari kelas yang sama (*local smoothness*).
- **Perbandingan dengan baseline:** Logistic Regression (*baseline*) terbatas pada satu bidang datar lurus (*linear hyperplane*) yang menjumlahkan bobot kata secara independen, sedangkan Kernel SVM (RBF) mampu melengkungkan batas keputusannya untuk menangkap interaksi non-linear antar-kombinasi kata kunci dalam berita.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.svm import SVC

model_advanced = SVC(
    kernel='rbf',
    C=1.0,
    gamma='scale',
    class_weight='balanced',
    cache_size=1000,
    random_state=42
)
model_advanced.fit(X_train_tfidf, y_train)
y_val_pred_svm = model_advanced.predict(X_val_tfidf)
```

*(Implementasi lengkap terdapat pada `notebooks/03_model_design_advanced_ml.ipynb`)*

**Hasil Awal Parameter Default pada Validation Set (Sebelum Tuning Minggu 4):**
- **Train Accuracy / Train F1:** `0.9985` / `0.9977` *(selisih dengan validasi hanya `0.0165`, menunjukkan generalisasi stabil tanpa overfitting berlebih)*
- **Validation Accuracy:** `0.9820` (`6.071` dari `6.182` sampel terprediksi tepat)
- **Validation Precision:** `0.9762`
- **Validation Recall:** `0.9679`
- **Validation F1-Score:** `0.9720`
- **Validation ROC-AUC:** `0.9971`
- **Jumlah Support Vectors:** `5.846` | **Training Time:** `97.070` detik | **Validation Inference Time:** `60.5096` detik

![Confusion Matrix Validation Advanced SVM](reports/figures/fig5_cm_val_advanced_svm.png)

#### Perbandingan Awal Baseline vs Advanced (Validation Set — Checkpoint 2)

| Model | Val Accuracy | Val Precision | Val Recall | Val F1-Score | Val ROC-AUC | Train Time (s) |
|-------|--------------|---------------|------------|--------------|-------------|----------------|
| Model 1: Logistic Regression (Baseline) | `0.9767` | `0.9570` | `0.9714` | `0.9641` | `0.9958` | `0.136` |
| Model 2: Kernel SVM – RBF (Parameter Awal) | `0.9820` | `0.9762` | `0.9679` | `0.9720` | `0.9971` | `86.941` |

![Perbandingan Awal Baseline vs Advanced](reports/figures/fig6_val_comparison_m1_m2.png)

**Ringkasan Perbandingan Awal:**  
Pada parameter awal, **Kernel SVM (RBF)** unggul dibandingkan **Logistic Regression** pada metrik utama **Val F1-Score** (`0.9720` vs `0.9641`, naik `+0.79%`), **Val Accuracy** (`0.9820` vs `0.9767`), dan **Val Precision** (`0.9762` vs `0.9570` — menekan kesalahan *false positive* berita fakta yang dituduh hoaks menjadi hanya `47` kasus dari `4.190` berita valid). Namun, peningkatan performa non-linear ini memiliki *trade-off* waktu pelatihan yang jauh lebih lama (`86,941` detik dibanding `0,136` detik pada *baseline*). Optimasi *hyperparameter* `C` dan `gamma` pada SVM akan dilanjutkan di Minggu 4 (Bab 6.2.4–6.2.6).

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```text
- kernel: 'rbf'
- C: 3.0 (hasil terbaik CV; default awal: 1.0)
- gamma: 0.5 (hasil terbaik CV; default awal: 'scale')
- class_weight: 'balanced'
- random_state: 42
```

**Hyperparameter Tuning:**
- Metode: Grid Search (`GridSearchCV` dibungkus dalam `Pipeline(TfidfVectorizer -> SVC)` agar vektorisasi TF-IDF di-`fit` ulang secara independen di tiap *fold* tanpa *data leakage*)
- Search space: `C: [0.5, 1.0, 3.0]` dan `gamma: ['scale', 0.5]` (total 6 kombinasi kandidat)
- Skema validasi: 3-Fold `StratifiedKFold` (`random_state=42`) pada *training set* (`18.545` baris) dengan `scoring='f1'`, lalu dievaluasi pada *validation set* (`6.182` baris)
- Best parameters: `{'clf__C': 3.0, 'clf__gamma': 0.5}`
- Skor validasi sebelum vs sesudah tuning: Sebelum tuning (`C=1.0, gamma='scale'`): Val Accuracy = `0.9820`, Val F1-Score = `0.9720` | Sesudah tuning (`C=3.0, gamma=0.5`): Val Accuracy = `0.9806`, Val F1-Score = `0.9697` (Best CV F1 = `0.9644`). Meski skor rata-rata CV naik tipis, Val F1 turun `-0.0023` karena `C=3.0` memperlemah regularisasi (`Train F1 = 0.9994`), sehingga parameter awal `C=1.0, gamma='scale'` terbukti sudah berada di titik generalisasi yang optimal.

#### 6.2.5 Kontrol Overfitting  **[O]**
Pengendalian *overfitting* pada Kernel SVM dilakukan dengan membatasi rentang parameter regularisasi `C` (`0.5`–`3.0`) agar margin tidak terlalu kaku mengikuti *noise*, mengatur lebar kernel `gamma` (`'scale'` dan `0.5`) supaya batas keputusan non-linear tetap halus, serta membatasi dimensi kosakata TF-IDF (`max_features=10000`, `min_df=3`) di dalam `Pipeline` CV dengan simpangan baku skor antar-*fold* yang sangat stabil (`std_test_score` = `0.0017`–`0.0028`).

#### 6.2.6 Hasil Model  **[O → P]**

Hasil evaluasi Model 2 (Kernel SVM — Tuned) pada **Validation Set (`6.182` sampel: `4.190` Fakta, `1.992` Hoaks)**:
- **Train F1-Score:** `0.9994` | **Validation F1-Score:** `0.9697` (*Generalization Gap*: `0.0297`)
- **Validation Accuracy:** `0.9806` | **Precision:** `0.9761` | **Recall:** `0.9634` | **ROC-AUC:** `0.9973`
- **Confusion Matrix Validation Set:** `4.143` True Negative, `47` False Positive, `73` False Negative, dan `1.919` True Positive (total waktu tuning: `1586.62` detik).

![Confusion Matrix Validation SVM Tuned](reports/figures/fig8_cm_val_advanced_svm_tuned.png)

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** Neural Network Sederhana (`Embedding + GlobalAveragePooling1D + 2 Dense Hidden Layers`)

** (Centang) Jenis Deep Learning: **
- [x] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Sesuai konsep dasar *Neural Network* yang dipelajari di perkuliahan, arsitektur *Embedding + Dense Layers* (MLP pada ruang *embedding*) dipilih karena mampu mempelajari representasi vektor padat (*learned vector embeddings*) untuk 10.000 kosakata secara otomatis selama proses *backpropagation*, bukan sekadar menghitung frekuensi mentah seperti *Bag-of-Words*. Selain itu, arsitektur dengan 2 *hidden layers* (`Dense 64 -> Dense 32`) memenuhi syarat minimum *deep learning*, cukup ringan untuk dieksperimenkan secara sistematis di Google Colab, serta mudah didiagnosis perilaku *loss* dan *overfitting*-nya.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

- **Inductive bias arsitektur:** Lapisan *Embedding* mengasumsikan kata-kata dengan fungsi semantik serupa dalam konteks berita politik akan menempati posisi vektor yang berdekatan di ruang vektor padat (*dense embedding*). Lapisan `GlobalAveragePooling1D` mengasumsikan makna keseluruhan dokumen dapat direpresentasikan oleh rata-rata vektor seluruh katanya (*permutation-invariant*), lalu dua lapisan `Dense` (ReLU) membentuk kombinasi non-linear dari fitur semantik tersebut.
- **Hypothesis space:** Himpunan seluruh fungsi komposisi non-linear berlapis ($h_W = g_{W_2} \circ f_{W_1}$) yang pada desain awal Minggu 4 memiliki `646.273` parameter terlatih (`embed_dim=64`), lalu diringkas pada model final teroptimasi Minggu 5 (`Exp-3`, `embed_dim=32`) menjadi **324.225 parameter terlatih** agar lebih tahan terhadap *overfitting* dan lebih efisien secara komputasi.

**Deskripsi Layer (Arsitektur Final Teroptimasi — `Exp-3`):**
```text
1. Input Layer            : shape (150,) — urutan indeks token kata
2. Embedding              : vocab_size=10.000, output_dim=32 (320.000 params)
3. GlobalAveragePooling1D : merata-ratakan tensor (150, 32) -> vektor (32,) (0 params)
4. Dense (Hidden Layer 1) : 64 units, activation='relu', L2=1e-4 (2.112 params)
5. Dropout                : rate=0.5 (0 params)
6. Dense (Hidden Layer 2) : 32 units, activation='relu', L2=1e-4 (2.080 params)
7. Dropout                : rate=0.4 (0 params)
8. Dense (Output Layer)   : 1 unit, activation='sigmoid' (33 params)

Trainable parameters : 324,225 (1.24 MB)
Non-trainable params : 0
Optimizer params     : 648,452 (state internal Adam saat model dimuat ulang)
Total params         : 972,677 (3.71 MB)
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

- **Input shape:** `(150,)` berupa vektor bilangan bulat (*integer sequence*) hasil tokenisasi sepanjang 150 token per artikel.
- **Preprocessing khusus untuk DL:**
  1. **Tokenisasi (`Tokenizer`):** Mengonversi teks bersih menjadi indeks integer dengan batas `num_words=10000` dan token `<OOV>` untuk kata di luar kamus; di-`fit_on_texts` **hanya pada *training set*** untuk mencegah *data leakage*.
  2. **Sequence Padding & Truncation (`pad_sequences`):** Menyamakan panjang seluruh teks menjadi tepat `maxlen=150` token dengan *post-padding* (menambahkan angka `0` di akhir teks pendek) dan *post-truncating* (memotong teks yang lebih dari 150 kata) berdasarkan hasil EDA distribusi panjang kata.
  3. **Class Weighting:** Menerapkan `class_weight` hasil hitungan dari `y_train` saat `model.fit()` untuk mengompensasi ketimpangan kelas (~2:1).

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration (Konfigurasi Final Terpilih — `Exp-3`):**
```text
- Optimizer       : Adam
- Learning rate   : 0.0003 (3e-4) dengan penjadwalan adaptif ReduceLROnPlateau
- Loss function   : binary_crossentropy (+ penalti regularisasi L2 = 1e-4 pada Dense layers)
- Metrics         : accuracy, precision, recall (F1-Score & ROC-AUC dihitung pada validation set)
- Batch size      : 128
- Epochs          : Maksimum 18 (berjalan 17 epoch, titik val_loss terbaik pada Epoch 13)
- Validation data : Validation set terpisah (6.182 sampel, tanpa menyentuh test set)
- Callbacks       : ModelCheckpoint (monitor='val_loss', save_best_only=True),
                    EarlyStopping (monitor='val_loss', patience=4, start_from_epoch=10),
                    ReduceLROnPlateau (monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5)
- Regularisasi    : Embedding dim diperkecil (64 -> 32), Dropout(0.5) & Dropout(0.4),
                    L2(0.0001), dan class_weight balanced ({0: 0.7377, 1: 1.5516})
```

**Eksperimen Optimasi (3 Konfigurasi Dibandingkan pada Validation Set — `notebooks/05_deep_learning_optimization.ipynb`):**

| Eksperimen | Embed Dim | Learning Rate | Batch Size | Regularisasi | Epochs Run (Best) | Best Val Loss | Val Accuracy | Val Precision | Val Recall | Val F1-Score | Val ROC-AUC | Train Time (s) |
|------------|-----------|---------------|------------|--------------|-------------------|---------------|--------------|---------------|------------|--------------|-------------|----------------|
| **Exp-1 (Baseline DL)** | 64 | 0.0010 | 64 | Dropout(0.4/0.3), L2=0.0 | 15 (Ep. 5) | `0.0623` | `0.9803` | `0.9666` | `0.9724` | `0.9695` | `0.9970` | `47.26` |
| **Exp-2 (Regularized LR)** | 32 | 0.0005 | 64 | Dropout(0.5/0.4), L2=1e-4 | 15 (Ep. 7) | `0.0729` | `0.9798` | `0.9647` | `0.9729` | `0.9688` | `0.9967` | `33.02` |
| **Exp-3 (Smooth Batch) ★** | **32** | **0.0003** | **128** | **Dropout(0.5/0.4), L2=1e-4** | **17 (Ep. 13)** | **`0.0740`** | **`0.9819`** | **`0.9747`** | **`0.9689`** | **`0.9718`** | **`0.9963`** | **`25.34`** |

**Alasan Pemilihan Konfigurasi Final (`Exp-3: Smooth Batch`):**  
`Exp-3` dipilih sebagai model Deep Learning final karena meraih **Val F1-Score tertinggi (`0.9718`)**, **Val Accuracy tertinggi (`0.9819`)**, **Val Precision tertinggi (`0.9747`)**, kurva pembelajaran paling stabil tanpa lonjakan *val_loss*, serta **waktu training paling efisien (`25.34` detik)** dibandingkan `Exp-1` (`47.26` detik) dan `Exp-2` (`33.02` detik). Meskipun angka `Best Val Loss` `Exp-3` (`0.0740`) tampak sedikit lebih tinggi dibanding `Exp-1` (`0.0623`), hal tersebut disebabkan oleh tambahan komponen penalti regularisasi **L2 (`0.0001`)** yang dijumlahkan langsung ke fungsi *loss* oleh Keras, sementara kinerja klasifikasi aktualnya justru lebih unggul.

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow `2.21.0` / Keras (`notebooks/04_deep_learning_design.ipynb` & `notebooks/05_deep_learning_optimization.ipynb`)
```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

model_dl = keras.Sequential([
    layers.Input(shape=(150,), name="input_sequence"),
    layers.Embedding(input_dim=10000, output_dim=32, name="word_embedding"),
    layers.GlobalAveragePooling1D(name="global_avg_pooling"),
    layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4), name="dense_hidden_1"),
    layers.Dropout(0.5, name="dropout_1"),
    layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4), name="dense_hidden_2"),
    layers.Dropout(0.4, name="dropout_2"),
    layers.Dense(1, activation='sigmoid', name="output_sigmoid")
], name="NewsDisinfo_exp3")

model_dl.compile(
    optimizer=keras.optimizers.Adam(learning_rate=3e-4),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall')]
)

history = model_dl.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=18,
    batch_size=128,
    class_weight=class_weight_dict,
    callbacks=[model_checkpoint, early_stopping, reduce_lr]
)
```

**Hasil Sanity Check Awal Minggu 4 (5 Epoch Pertama — `embed_dim=64`, `lr=1e-3`):**
- Model berjalan *end-to-end* tanpa error dengan *training loss* menurun konsisten dari `0.2586` (Epoch 1) menjadi `0.0365` (Epoch 5) dalam `18.39` detik. Pada *validation set*, performa memuncak di Epoch 2 (`val_accuracy: 0.9678`, `val_loss: 0.0932`) lalu mulai menunjukkan gejala *overfitting* pada Epoch 3–5 (`val_loss` naik ke `0.2279`), yang kemudian diatasi pada tahap optimasi Minggu 5 (`Exp-3`).

![Sanity Check DL](reports/figures/fig7_dl_sanity_check.png)

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
`25.34` detik untuk konfigurasi final `Exp-3` (`17` epochs; total seluruh 3 eksperimen: `105.62` detik).

**Computational Resource:**  
NVIDIA T4 GPU (High-RAM), Google Colab — TensorFlow `2.21.0`.

**Training History Visualization:**

![Training & Validation History Model Final DL](reports/figures/fig9_dl_final_training_history.png)

![Perbandingan Validation Loss 3 Eksperimen DL](reports/figures/fig10_dl_experiments_val_loss.png)

**Analisis Training & Diagnosis Optimasi:**
- **Apakah model mengalami overfitting?** Terkontrol dengan sangat baik pada `Exp-3`. Berbeda dengan `Exp-1` yang sempat mengalami lonjakan *val_loss* tajam di Epoch 3–4 (`0.0932 -> 0.1506`), pada `Exp-3` *training loss* dan *validation loss* turun beriringan secara halus hingga Epoch 13 (`Train Acc: 0.9903`, `Val Acc: 0.9819`, selisih hanya `0.0084`). Setelah Epoch 13, *val_loss* mulai mendatar dan naik sangat tipis (`0.0740 -> 0.0769` di Epoch 17), sehingga bobot optimal pada Epoch 13 berhasil diamankan secara otomatis oleh `ModelCheckpoint`.
- **Apakah model sudah converge?** Ya. Penurunan *validation loss* melambat dan stabil di kisaran `0.0740–0.0748` sejak Epoch 11 hingga Epoch 15, menandakan model telah mencapai titik konvergensi.
- **Apakah perlu lebih banyak epoch?** Tidak. Pelatihan dihentikan otomatis oleh `EarlyStopping` pada Epoch 17 setelah 4 *epoch* tanpa perbaikan *val_loss* sejak Epoch 13, sehingga menambah *epoch* lebih lanjut hanya akan memicu *overfitting*.
- **Apakah learning rate sesuai?** Sangat sesuai. *Learning rate* awal `0.0003` pada *batch size* `128` menghilangkan osilasi drastis yang sebelumnya terjadi pada `lr=0.001` (`Exp-1`), dan `ReduceLROnPlateau` menurunkan *learning rate* secara adaptif menjadi `0.00015` (Epoch 15) lalu `0.000075` (Epoch 17) untuk penghalusan akhir.

#### 6.3.7 Model Summary
```text
Model: "NewsDisinfo_exp3"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ word_embedding (Embedding)      │ (None, 150, 32)        │       320,000 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ global_avg_pooling              │ (None, 32)             │             0 │
│ (GlobalAveragePooling1D)        │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_hidden_1 (Dense)          │ (None, 64)             │         2,112 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (Dropout)             │ (None, 64)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_hidden_2 (Dense)          │ (None, 32)             │         2,080 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (Dropout)             │ (None, 32)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ output_sigmoid (Dense)          │ (None, 1)              │            33 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 972,677 (3.71 MB)
 Trainable params: 324,225 (1.24 MB)
 Non-trainable params: 0 (0.00 B)
 Optimizer params: 648,452 (2.47 MB)
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

Sesuai dengan formulasi *Learning Problem* (Bab 3.2) pada tugas klasifikasi biner dengan distribusi kelas *mild imbalance* (Fakta `67,78%` vs Hoaks `32,22%`), evaluasi pada **Test Set (`6.182` sampel: `4.190` Fakta, `1.992` Hoaks)** menggunakan lima metrik:
- **F1-Score (Metrik Utama):** Menyeimbangkan *Precision* dan *Recall* secara harmonis sehingga model tidak hanya mengejar akurasi tinggi dari kelas mayoritas.
- **Precision:** Mengukur seberapa jarang berita jurnalistik yang sah salah dituduh sebagai hoaks (*False Positive*)—penting untuk menjaga kebebasan informasi (SDG 16.10).
- **Recall:** Mengukur seberapa banyak teks hoaks/provokatif yang berhasil dijaring agar tidak lolos menyebar ke publik (*False Negative*).
- **Accuracy & ROC-AUC:** Mengukur ketepatan klasifikasi secara menyeluruh serta kemampuan model memisahkan skor probabilitas kedua kelas di berbagai ambang batas (*threshold*).

**Justifikasi pemilihan metrik:** 
Pemilihan kelima metrik ini selaras langsung dengan **Objective di Bab 3.2** dan pertimbangan etika **SDG 16 Target 16.10** karena dua alasan utama:
1. **Accuracy saja tidak cukup akibat ketimpangan kelas (*mild imbalance*):** Pada dataset dengan proporsi `67,78%` Fakta (`0`) dan `32,22%` Hoaks (`1`), model "malas" (*dummy classifier*) yang menebak seluruh berita sebagai Fakta (`0`) akan tetap memperoleh *Accuracy* sebesar **`67,78%`**, padahal gagal total (`0%` *Recall*) dalam mendeteksi disinformasi. Oleh karena itu, *Accuracy* tidak dapat berdiri sendiri sebagai ukuran keberhasilan.
2. **Menyeimbangkan dua risiko kesalahan prediksi (Bab 3.2 & SDG 16.10):** Sesuai *Objective* untuk menekan *False Positive* dan *False Negative* secara seimbang, **Precision** dibutuhkan agar berita jurnalistik yang sah tidak salah dilabeli hoaks (menjaga kebebasan informasi), sementara **Recall** memastikan narasi hoaks tidak lolos ke publik (menjamin akses informasi yang kredibel). **F1-Score** menggabungkan keduanya menjadi satu metrik utama yang adil, sedangkan **ROC-AUC** mengevaluasi kualitas pemisahan probabilitas yang dihasilkan oleh optimasi *Binary Cross-Entropy Loss* di seluruh variasi ambang batas (*threshold*).

### 7.2 Hasil Evaluasi Model (pada Test Set)

Evaluasi dilakukan tepat satu kali pada `notebooks/06_evaluation_comparison.ipynb` menggunakan konfigurasi terbaik masing-masing model berdasarkan hasil validasi Minggu 3–5.

![Confusion Matrix 3 Model pada Test Set](reports/figures/fig11_test_confusion_matrices.png)

#### 7.2.1 Model 1 — Logistic Regression (Tuned: `C=10.0, solver='lbfgs'`)
- **Test Accuracy:** `0.9795` | **Precision:** `0.9619` | **Recall:** `0.9749` | **F1-Score:** `0.9683` | **ROC-AUC:** `0.9974`
- **Confusion Matrix:** `4.113` True Negative, `77` False Positive, `50` False Negative, `1.942` True Positive.
- **Waktu Komputasi:** Training `0.18` detik | Inference `0.0037` detik (`6.182` sampel).

#### 7.2.2 Model 2 — Kernel SVM (RBF: `C=1.0, gamma='scale'`)
- **Test Accuracy:** `0.9806` | **Precision:** `0.9708` | **Recall:** `0.9689` | **F1-Score:** `0.9698` | **ROC-AUC:** `0.9975`
- **Confusion Matrix:** `4.132` True Negative, `58` False Positive, `62` False Negative, `1.930` True Positive.
- **Waktu Komputasi:** Training `59.92` detik | Inference `41.9127` detik (`6.182` sampel).

#### 7.2.3 Model 3 — Deep Learning (`Exp-3: Smooth Batch — Embedding 32 + 2 Dense Hidden Layers`)
- **Test Accuracy:** `0.9829` | **Precision:** `0.9715` | **Recall:** `0.9754` | **F1-Score:** `0.9734` | **ROC-AUC:** `0.9967`
- **Confusion Matrix:** `4.133` True Negative, `57` False Positive, `49` False Negative, `1.943` True Positive.
- **Waktu Komputasi:** Training `27.40` detik | Inference `1.9332` detik (`6.182` sampel di L4 GPU Google Colab).

**Training History:**  
Training Time: 
`25.34` detik untuk konfigurasi final `Exp-3` (`17` epochs; total seluruh 3 eksperimen: `105.62` detik).

Computational Resource:  
NVIDIA T4 GPU (High-RAM), Google Colab — TensorFlow `2.21.0`.

Training History Visualization:

![Training & Validation History Model Final DL](reports/figures/fig9_dl_final_training_history.png)

![Perbandingan Validation Loss 3 Eksperimen DL](reports/figures/fig10_dl_experiments_val_loss.png)


**Test Set Predictions:**  
**5 Contoh Prediksi Benar Model 3 (Deep Learning) pada Test Set:**

| Cuplikan Teks Asli | Aktual | Prediksi DL | Prob. Hoaks |
|--------------------|--------|-------------|-------------|
| *Benny K Harman: Banyak Tokoh Cemas Jika Anies ...* | 0 (Fakta) | 0 (Fakta) | `0.0000` |
| *Belum Punya Pengalaman Politik, Giring Diangga...* | 0 (Fakta) | 0 (Fakta) | `0.0000` |
| *Nadiem: Guru Harusnya Dukung Aturan Tunjangan ...* | 0 (Fakta) | 0 (Fakta) | `0.0034` |
| *Jokowi Umumkan Jadwal Pemilu 2024, Kobar Tetap...* | 0 (Fakta) | 0 (Fakta) | `0.1332` |
| *Partai Demokrat Gelar Rapimnas Hari Ini: Bahas...* | 0 (Fakta) | 0 (Fakta) | `0.0000` |

**5 Contoh Prediksi Salah Model 3 (Deep Learning) pada Test Set (*Error Analysis*):**

| Cuplikan Teks Asli | Aktual | Prediksi DL | Prob. Hoaks | Analisis Penyebab Kesalahan |
|--------------------|--------|-------------|-------------|-----------------------------|
| *Tujuh Bulan Terakhir Ada 771 Hoaks, Mayoritas ...* | 0 (Fakta) | 1 (Hoaks) | `0.7873` | **False Positive:** Berita sah yang justru memberitakan statistik hoaks; keberadaan kata `"hoaks"` menarik skor ke kelas 1. |
| *[KLARIFIKASI] Google Ubah Foke Jadi Ahok di ‘S...* | 1 (Hoaks) | 0 (Fakta) | `0.0669` | **False Negative:** Tag `[KLARIFIKASI]` terhapus oleh aturan regex `[...]`, sementara sisa kalimat berbentuk pertanyaan pendek yang ambigu. |
| *Tanggapi Pernyataan Ade Armando, Ini Pernyataa...* | 0 (Fakta) | 1 (Hoaks) | `0.9153` | **False Positive:** Judul berita arus utama bergaya *clickbait* ("Ini Pernyataan...") memicu pola bahasa provokatif. |
| *Luhut Sebut Kasus Covid-19 Naik karena Pelaku ...* | 0 (Fakta) | 1 (Hoaks) | `0.5362` | **False Positive (Ambang Batas):** Probabilitas tepat di atas `0.50`; topik pandemi sering tumpang tindih dengan narasi disinformasi di data latih. |
| *Mengenang Roeslan Abdulgani, Seksi Sibuk Saat ...* | 0 (Fakta) | 1 (Hoaks) | `0.5262` | **False Positive (Ambang Batas):** Gaya penulisan artikel fitur/sejarah berbeda dari struktur berita politik harian biasa. |


### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Train F1 | Val F1 | Gen Gap (Tr–Te) | Train Time (s) | Infer Time (s) |
|-------|---------------|----------------|-------------|---------------|--------------|----------|--------|-----------------|----------------|----------------|
| **Model 1: Logistic Regression (Tuned)** | `0.9795` | `0.9619` | `0.9749` | `0.9683` | `0.9974` | `0.9959` | `0.9692` | `0.0276` | `0.18` | `0.0037` |
| **Model 2: Kernel SVM – RBF** | `0.9806` | `0.9708` | `0.9689` | `0.9698` | `0.9975` | `0.9977` | `0.9720` | `0.0279` | `59.92` | `41.9127` |
| **Model 3: Deep Learning (`Exp-3`) ★** | **`0.9829`** | **`0.9715`** | **`0.9754`** | **`0.9734`** | `0.9967` | `0.9916` | `0.9721` | **`0.0182`** | `27.40` | `1.9332` |

![Perbandingan Final 3 Model pada Test Set](reports/figures/fig12_final_model_comparison.png)

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   **Model 3 — Deep Learning (`Exp-3: Smooth Batch`)** merupakan model terbaik secara keseluruhan. Model ini meraih skor tertinggi pada empat metrik evaluasi utama sekaligus di *Test Set* (**Test Accuracy `0.9829`**, **Test F1-Score `0.9734`**, **Test Precision `0.9715`**, dan **Test Recall `0.9754`**), serta menghasilkan jumlah kesalahan paling sedikit, yaitu hanya `106` kesalahan dari `6.182` artikel uji (`57` *False Positive* dan `49` *False Negative*).

2. **Perbandingan dengan Baseline:**  
   Dibandingkan **Model 1 — Logistic Regression (Tuned)** sebagai *baseline* (`Test Accuracy = 0.9795`, `Test F1-Score = 0.9683`, total `127` kesalahan):
   - **Model 2 (Kernel SVM – RBF)** meningkatkan `Test Accuracy` sebesar `+0.11%` (menjadi `0.9806`) dan `Test F1-Score` sebesar `+0.15%` (menjadi `0.9698`). Peningkatan utamanya ada pada `Test Precision` yang naik `+0.89%` (`0.9619 -> 0.9708`, menekan *False Positive* dari `77` menjadi `58` kasus), meskipun `Test Recall` turun tipis `-0.60%` (`0.9749 -> 0.9689`).
   - **Model 3 (Deep Learning `Exp-3`)** mengungguli *baseline* di seluruh metrik klasifikasi: `Test Accuracy` naik `+0.34%` (`0.9795 -> 0.9829`), `Test F1-Score` naik `+0.51%` (`0.9683 -> 0.9734`), `Test Precision` naik `+0.96%` (`0.9619 -> 0.9715`), dan `Test Recall` naik `+0.05%` (`0.9749 -> 0.9754`), sehingga total kesalahan berkurang dari `127` kasus menjadi `106` kasus.

3. **Trade-off:**  
   - **Logistic Regression** unggul mutlak dalam efisiensi komputasi (waktu latih `0.18` detik dan inferensi `0.0037` detik untuk `6.182` berita) serta interpretabilitas koefisien kata yang transparan, dengan selisih `Test F1` hanya `-0.51%` dari model terbaik—ideal untuk lingkungan *resource* terbatas (*CPU-only*).
   - **Kernel SVM (RBF)** meningkatkan ketepatan batas keputusan dibanding *baseline*, tetapi memiliki *trade-off* waktu latih (`59.92` detik) dan inferensi yang sangat lambat (`41.9127` detik) akibat perhitungan jarak terhadap ribuan *support vectors*, sehingga kurang praktis untuk pemrosesan *real-time*.
   - **Deep Learning (`Exp-3`)** menawarkan keseimbangan paling optimal: performa dan generalisasi terbaik dengan waktu latih moderat (`27.40` detik) serta waktu inferensi cepat (`1.9332` detik untuk `6.182` artikel atau `~0,3 ms/artikel`).

4. **Error Analysis:**  
   Pada Model 1 (`77` FP vs `50` FN) dan Model 3 (`57` FP vs `49` FN), kesalahan sedikit lebih banyak terjadi pada **False Positive** (berita fakta yang salah diklasifikasikan sebagai hoaks), sedangkan pada Model 2 sedikit lebih banyak pada **False Negative** (`58` FP vs `62` FN). Berdasarkan inspeksi sampel kesalahan Model 3 pada *Test Set*, terdapat empat jenis kasus yang paling sulit diprediksi:
   - **Berita fakta yang membahas isu/statistik hoaks** (misal: *"Tujuh Bulan Terakhir Ada 771 Hoaks, Mayoritas..."*, prob. hoaks `0.7873`): keberadaan kata *"hoaks"* di dalam berita valid menarik prediksi model ke kelas `1` karena model belum memahami konteks kalimat secara utuh.
   - **Judul berita arus utama bergaya *clickbait*** (misal: *"Tanggapi Pernyataan Ade Armando, Ini Pernyataa..."*, prob. hoaks `0.9153`): struktur judul pancingan (*curiosity gap*) menyerupai gaya narasi provokatif di data latih.
   - **Klaim singkat yang kehilangan konteks tag** (misal: *"[KLARIFIKASI] Google Ubah Foke Jadi Ahok di 'S..."*, prob. hoaks `0.0669`): penghapusan tag kurung siku `[...]` pada *preprocessing* menyisakan kalimat pendek yang minim kata kunci emosional sehingga lolos sebagai fakta (*False Negative*).
   - **Kasus ambang batas (*borderline*, probabilitas `0.52–0.54`)**: terjadi pada topik yang sering tumpang tindih dengan disinformasi (seperti pandemi Covid-19) atau artikel bergaya fitur/sejarah yang struktur bahasanya berbeda dari berita politik harian.

5. **Overfitting/Underfitting & Generalization Gap:**  
   Perbandingan performa **Train vs Validation vs Test (F1-Score)** menunjukkan ketiga model berada pada kondisi *good fit* tanpa gejala *underfitting* (seluruh skor $> 0.968$):
   - **Model 1 (Logistic Regression):** Train F1 `0.9959` | Val F1 `0.9692` | Test F1 `0.9683` (*Generalization Gap* Train–Test = `0.0276`; selisih Val–Test = `0.0009`).
   - **Model 2 (Kernel SVM):** Train F1 `0.9977` | Val F1 `0.9720` | Test F1 `0.9698` (*Generalization Gap* Train–Test = `0.0279`; selisih Val–Test = `0.0022`).
   - **Model 3 (Deep Learning `Exp-3`):** Train F1 `0.9916` | Val F1 `0.9721` | Test F1 `0.9734` (*Generalization Gap* Train–Test = **`0.0182`**; selisih Val–Test = `-0.0013`).  
   Model 3 memiliki *generalization gap* paling sempit (`1,82%`) dibandingkan kedua model klasik (`~2,76%–2,79%`). Hal ini membuktikan strategi optimasi Minggu 5—pengecilan dimensi *embedding* (`64 -> 32`), `Dropout (0.5/0.4)`, regularisasi `L2 (1e-4)`, dan penyimpanan bobot terbaik via `ModelCheckpoint`—berhasil menekan *overfitting* secara efektif, sekaligus mengonfirmasi tidak adanya *data leakage* karena skor *Test Set* sejajar dengan *Validation Set*.

6. **Kesesuaian Inductive Bias:**  
   Asumsi *inductive bias* masing-masing model terbukti selaras dengan perilaku datanya. Pemisah linear aditif pada *Logistic Regression* sudah cukup kuat (`Test F1 = 0.9683`) karena banyak kosakata provokatif memiliki bobot penentu langsung, sedangkan *kernel* RBF pada SVM mampu memperbaiki presisi lewat batas keputusan non-linear. Pada Model 3, *learned word embeddings* (32 dimensi) terbukti paling efektif menangkap kemiripan makna antarkata politik dibanding frekuensi mentah TF-IDF; namun sifat *permutation-invariant* dari `GlobalAveragePooling1D` (yang merata-ratakan vektor kata tanpa membaca urutan kalimat) menjelaskan mengapa artikel berita fakta yang memuat kata *"hoaks"* masih dapat memicu *False Positive*.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Berdasarkan hasil audit bobot fitur pada Bab 6.1.5 dan *error analysis* Bab 7.2.3 (berita sah bertajuk *"Tujuh Bulan Terakhir Ada 771 Hoaks..."* salah diprediksi sebagai hoaks), dilakukan satu iterasi umpan balik kembali ke tahap **[L] Data Preparation** pada Sel 4 `notebooks/06_evaluation_comparison.ipynb`:

| Komponen Iterasi | Deskripsi |
|------------------|-----------|
| **Temuan Evaluasi [P]** | (1) Sel kolom `Clean Narasi` yang kosong pada data TurnBackHoax terkonversi menjadi string literal `"nan"` dan menjadi fitur #1 pendorong prediksi hoaks (bobot `+11.7595`); (2) Kata `"hoax"` / `"hoaks"` ikut menjadi jalan pintas (*subtle leakage*) sehingga berita fakta yang *membahas topik hoaks* ikut terdeteksi sebagai hoaks. |
| **Tahap Tujuan Umpan Balik** | **[L] Learning Problem & Data Preparation** (`load_all_splits(fix_nan_hoax_leak=True)`). |
| **Tindakan Perbaikan** | Mengubah `.astype(str)` menjadi `.fillna('').astype(str)` agar sel kosong tidak menghasilkan token `"nan"`, serta menambahkan pola `r'\bnan\b'`, `r'\bhoax\b'`, dan `r'\bhoaks\b'` ke dalam daftar `MEDIA_LEAK_WORDS`. |
| **Hasil Sebelum vs Sesudah Iterasi (Transparan)** | **Logistic Regression (Tuned) pada Test Set:**<br>- *Sebelum Iterasi:* Test Accuracy = `0.9795` \| Test F1-Score = `0.9683`<br>- *Sesudah Iterasi (Bebas Leakage):* Test Accuracy = `0.9772` (`-0.23%`) \| Test F1-Score = `0.9637` (`-0.46%`)<br>- **Verifikasi Top 5 Fitur Hoaks Pasca-Iterasi:** Token `"nan"` dan `"hoax"` hilang 100%, tergantikan oleh pola narasi disinformasi aktual: `foto` (`+8.76`), `artikel` (`+8.45`), `video` (`+7.78`), `klarifikasi` (`+6.76`), dan `akun facebook` (`+5.90`). |
| **Kesimpulan Iterasi** | Meskipun metrik turun tipis `0.46%` karena "jalan pintas" tidak sah dihapus, performa tetap sangat tinggi (`97,72%` akurasi) dan model menjadi jauh lebih jujur secara ilmiah serta lebih siap menghadapi teks berita politik di dunia nyata. |
---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
**Model 3 — Deep Learning (`Exp-3: Smooth Batch`)** dengan arsitektur *Word Embedding* (32 dimensi), `GlobalAveragePooling1D`, dan dua *Dense Hidden Layers* (`64` dan `32` unit ReLU + `Dropout 0.5/0.4` + regularisasi `L2 = 1e-4`), dilatih menggunakan optimizer *Adam* (`learning_rate = 0.0003`, `batch_size = 128`).

**Alasan:**  
Berdasarkan evaluasi satu kali pada **Test Set (`6.182` sampel)**, Model 3 meraih skor tertinggi di empat metrik utama sekaligus: **Test Accuracy `0.9829` (`98,29%`)**, **Test F1-Score `0.9734`**, **Test Precision `0.9715`**, dan **Test Recall `0.9754`** (hanya `106` kesalahan dari `6.182` artikel), mengungguli *Logistic Regression Tuned* (`Test F1 = 0.9683`) maupun *Kernel SVM RBF* (`Test F1 = 0.9698`). Selain itu, Model 3 memiliki **generalization gap (`Train F1 - Test F1`) paling sempit sebesar `0.0182`**, membuktikan stabilitas generalisasi terbaik tanpa *overfitting*, dengan waktu inferensi yang sangat cepat (`1.9332` detik untuk `6.182` artikel atau `~0,3 ms/artikel`).

**Pencapaian Goals:**  
Seluruh tujuan proyek yang ditetapkan pada **Section 3.3 berhasil tercapai**:
1. **Pipeline Teks Bersih & Bebas Leakage (Tercapai):** Berhasil membangun alur pembersihan teks bahasa Indonesia (`30.909` artikel unik) dengan pemisahan *stratified* 60/20/20, transformasi fitur khusus pada *training set*, penyamaran entitas tokoh politik (`tokohpublik`), serta diperkuat iterasi pembersihan kebocoran token `"nan"` dan `"hoax"` pada Bab 7.5.
2. **Perbandingan Tiga Model Melampaui Target $> 80\%$ (Tercapai):** Ketiga model jauh melampaui target minimum *Accuracy* dan *F1-Score* $> 80\%$ pada *Test Set* (`97,95%` hingga `98,29%`).
3. **Pemilihan Model Terbaik & Analisis Trade-off (Tercapai):** Berhasil menetapkan *Deep Learning (`Exp-3`)* sebagai model utama dan *Logistic Regression* sebagai alternatif paling efisien untuk komputasi ringan (`CPU-only`).
4. **Prototipe Reproducible untuk SDG 16.10 (Tercapai):** Seluruh *notebook*, artefak model terlatih (`best_dl_model.keras` & `tokenizer_dl.pkl`), grafik evaluasi, dan antarmuka demo interaktif **Streamlit (`app.py`)** tersedia dan dapat direproduksi.

### 8.2 Key Insights

**Insight dari Data:**
- **Kebocoran Fitur Terselubung (*Subtle Data Leakage*) Sangat Kritis pada Teks Lintas Portal:** Penggabungan artikel fakta dari media arus utama (CNN, Kompas, Tempo) dan artikel klaim dari TurnBackHoax memunculkan *bias* identitas portal, nama tokoh politik, hingga string literal `"nan"` (akibat sel kosong yang dikonversi ke teks) dan kata `"hoax"`/`"hoaks"`. Membersihkan bocoran ini mencegah model mengambil "jalan pintas" tidak sah.
- **Perbedaan Pola Bahasa Jurnalistik vs Disinformasi:** Setelah seluruh atribut sumber dihapus, narasi hoaks politik tetap memiliki ciri leksikal yang kontras—cenderung memakai diksi sensasional dan rujukan unggahan media sosial (`foto`, `artikel`, `video`, `klarifikasi`, `akun facebook`) dibandingkan struktur pelaporan formal pada berita fakta.
- **Ketidakseimbangan Kelas Terkendali dengan *Stratified Split* & *Class Weight*:** Rasio kelas `67,78%` Fakta berbanding `32,22%` Hoaks berhasil ditangani tanpa *oversampling* buatan melalui pembagian *stratified* 60/20/20 dan pembobotan kelas seimbang (`class_weight='balanced'`), menjaga presisi dan *recall* tetap seimbang di atas `0,97`.

**Insight dari Modeling:**
- **Representasi *Dense Embedding* Lebih Unggul daripada *Sparse TF-IDF*:** Lapisan *Embedding* 32 dimensi pada *Deep Learning* mampu menangkap kedekatan semantik antarkosakata politik secara lebih kompak dan generalis dibanding matriks TF-IDF berdimensi tinggi, sehingga menghasilkan *generalization gap* terendah (`0.0182`).
- **Regularisasi & Penurunan Kapasitas Mengatasi *Overfitting* Teks:** Pada dataset teks berukuran menengah, memperkecil dimensi *embedding* (`64 -> 32`), menurunkan *learning rate* (`0.0003`), memperbesar *batch size* (`128`), serta memadukan `Dropout (0.5/0.4)` dan `L2 (1e-4)` terbukti menghilangkan lonjakan *validation loss* sekaligus mempercepat waktu latih hingga hampir dua kali lipat (`47.26 s -> 25.34 s`).
- **Trade-off Akurasi vs Efisiensi Komputasi:** *Kernel SVM (RBF)* membutuhkan waktu latih (`59.92 s`) dan inferensi (`41.91 s`) paling lama sehingga kurang cocok untuk sistem *real-time*, sedangkan *Logistic Regression* tetap menjadi opsi paling hemat sumber daya (`0.18 s` latih, `3,7 ms` inferensi) dengan selisih `Test F1` hanya `-0.51%` dari model *Deep Learning*.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | Merumuskan deteksi hoaks politik sebagai klasifikasi biner berbasis pola bahasa (mendukung SDG 16.10), melakukan *deduplikasi*, penghapusan *media leak words*, penyamaran entitas (`tokohpublik`), dan *stratified split* 60/20/20 sebelum transformasi fitur. | Kualitas pembersihan data dan pencegahan *data leakage* sejak awal jauh lebih menentukan kejujuran model daripada sekadar mengejar skor akurasi tinggi dari fitur artifisial. |
| **M** – Model Design | Membangun 3 keluarga model dengan kompleksitas bertahap: *Logistic Regression* (*baseline* linear TF-IDF), *Kernel SVM RBF* (*advanced* non-linear), dan *Neural Network* (*Embedding + GlobalAveragePooling1D + 2 Dense Layers*) serta memastikan *sanity check* berjalan baik. | Memulai dari *baseline* sederhana memberikan tolok ukur objektif dan transparansi bobot fitur untuk mengaudit apakah model belajar dari sinyal semantik yang benar. |
| **O** – Optimization | Melakukan *GridSearchCV* pada model ML klasik serta membandingkan 3 eksperimen optimasi *Deep Learning* ($\ge 10$ *epochs*) dengan variasi dimensi *embedding*, *learning rate*, *batch size*, `Dropout`, `L2`, `ReduceLROnPlateau`, dan `ModelCheckpoint`. | Mengatur keseimbangan kapasitas model, *learning rate* rendah, dan regularisasi mencegah model cepat menghafal data latih sekaligus meningkatkan performa pada *validation set*. |
| **P** – Predict & Evaluate | Mengevaluasi ketiga model terbaik tepat satu kali pada *Test Set*, melakukan *error analysis* pada sampel salah prediksi, dan menjalankan 1 iterasi umpan balik [P] $\rightarrow$ [L] untuk menghapus kebocoran token `"nan"` dan `"hoax"`. | Evaluasi jujur yang disertai analisis kesalahan nyata mampu mengungkap kelemahan *preprocessing* yang tersembunyi dan menghasilkan iterasi perbaikan yang bermakna. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Proyek ini menghasilkan prototipe sistem penyaringan awal (*early screening*) otomatis berbasis aplikasi web **Streamlit (`app.py`)** yang mampu menganalisis teks berita atau narasi politik berbahasa Indonesia dalam waktu kurang dari `1 milidetik` per artikel. Sistem ini dapat dimanfaatkan oleh tim pemeriksa fakta (*fact-checker*), jurnalis, moderator konten digital, maupun masyarakat umum sebagai indikator peringatan dini untuk memprioritaskan klaim politik yang berpotensi provokatif sebelum disebarkan lebih luas.

**Kontribusi terhadap SDGs:**  
Secara **tidak langsung**, proyek ini mendukung **SDG 16 (Peace, Justice and Strong Institutions) Target 16.10**, yaitu menjamin akses publik terhadap informasi yang kredibel dan melindungi kebebasan fundamental. Dengan membantu menyaring narasi disinformasi politik secara cepat, prototipe ini berkontribusi mengurangi polusi informasi di ruang digital. Namun secara **jujur dan terukur**, proyek ini masih berupa **prototipe akademik** yang menilai pola kebahasaan (*linguistic patterns*), **bukan sistem verifikasi fakta empiris** di lapangan. Selain itu, masih terdapat risiko *False Positive* (`57` kasus dari `6.182` artikel uji, seperti berita jurnalistik sah yang memberitakan statistik hoaks), sehingga hasil prediksi model **tidak boleh digunakan sebagai alat sensor otomatis** dan tetap wajib disertai verifikasi manusia (*human-in-the-loop*).

**Pembelajaran yang didapat:**  
Melalui pengerjaan proyek *end-to-end* ini, kami mempelajari bahwa rekayasa sistem *Machine Learning* dan *Deep Learning* yang andal menuntut disiplin metodologis di seluruh siklus hidupnya: menjaga *test set* tetap steril hingga tahap evaluasi akhir, melakukan diagnostik kurva *loss* untuk menyeimbangkan *bias-variance*, serta berani melakukan audit kritis dan umpan balik iteratif (*lifecycle feedback*) agar model benar-benar siap menghadapi kondisi data dunia nyata.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:

**Data:**
- [x] Mengumpulkan lebih banyak data — *Menambah korpus berita dan klaim politik terbaru (2025–2026) untuk mencegah concept drift serta menyeimbangkan proporsi kelas hoaks (`32,22%`).*
- [x] Menambah variasi data — *Menambahkan sampel teks pendek dari platform media sosial (X/Twitter, Facebook, TikTok) agar model tidak hanya terbiasa dengan struktur artikel portal berita dan TurnBackHoax.*
- [x] Feature engineering lebih lanjut — *Mempertahankan konteks negasi dan penanda struktural tertentu (seperti tag `[KLARIFIKASI]` yang sebelumnya terhapus aturan regex hingga memicu False Negative pada error analysis).*

**Model:**
- [x] Mencoba arsitektur DL yang lebih kompleks — *Mengganti `GlobalAveragePooling1D` (yang bersifat permutation-invariant) dengan arsitektur sekuensial seperti **Bi-LSTM** atau **1D-CNN** agar model memahami urutan kata dan membedakan berita yang membahas statistik hoaks dari narasi hoaks itu sendiri.*
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [x] Transfer learning dengan model yang lebih besar — *Melakukan fine-tuning model Transformer berbahasa Indonesia seperti **IndoBERT** atau **IndoRoBERTa** untuk menangkap konteks semantik, negasi, dan sarkasme politik secara lebih akurat.*

**Deployment:**
- [x] Membuat API (Flask/FastAPI) — *Membungkus model terlatih ke dalam REST API menggunakan **FastAPI** agar layanan deteksi mudah diintegrasikan ke ekstensi peramban maupun bot pemeriksa fakta.*
- [x] Membuat web application (Streamlit/Gradio) — *Menyempurnakan prototipe **Streamlit (`app.py`)** yang sudah dibuat dengan fitur Explainable AI (LIME/SHAP) untuk menyoroti kata kunci yang memicu skor prediksi.*
- [ ] Containerization dengan Docker
- [x] Deploy ke cloud (Heroku, GCP, AWS) — *Mempublikasikan aplikasi web dan layanan API ke platform cloud (Streamlit Community Cloud / GCP) agar dapat diakses publik secara real-time.*

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [x] Improving inference speed — *Mengonversi model ke format **ONNX Runtime** atau **TensorFlow Lite** untuk mempercepat waktu inferensi di lingkungan CPU-only saat menangani banyak permintaan pengguna sekaligus.*
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/davafw/id-political-disinformation-ml.git

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Struktur Folder Repository:**
```text
project-uas-ml-dl-news-disinformation/
├── README.md                                  # Laporan lengkap proyek (Bab 1–10 + Lampiran)
├── app.py                                     # Aplikasi demo interaktif Streamlit
├── requirements.txt                           # Daftar dependensi Python
├── .gitignore                                 # Pengecualian file sementara & dataset mentah
├── model/
│   ├── best_dl_model.keras                    # Model Deep Learning final teroptimasi (Exp-3)
│   └── tokenizer_dl.pkl                       # Tokenizer terlatih khusus training set
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb          # EDA & perumusan masalah [L]
│   ├── 02_data_preparation.ipynb              # Preprocessing, masking & stratified split [L]
│   ├── 03_model_design_baseline_ml.ipynb      # Baseline Logistic Regression [M]
│   ├── 03_model_design_advanced_ml.ipynb      # Advanced Kernel SVM (RBF) [M]
│   ├── 04_tuning_baseline_ml.ipynb            # GridSearchCV Baseline [O]
│   ├── 04_tuning_advanced_ml.ipynb            # GridSearchCV SVM [O]
│   ├── 04_deep_learning_design.ipynb          # Desain & sanity check awal DL [M]
│   ├── 05_deep_learning_optimization.ipynb    # 3 eksperimen optimasi DL >=10 epochs [O]
│   └── 06_evaluation_comparison.ipynb         # Evaluasi final Test Set & Iterasi Lifecycle [P]
└── reports/
    ├── dl_best_config.json                    # Konfigurasi pemenang DL (Exp-3)
    ├── dl_experiments_summary.csv             # Tabel hasil 3 eksperimen DL
    ├── final_test_comparison.csv              # Tabel perbandingan final 3 model pada Test Set
    └── figures/                               # Seluruh grafik (fig1 s.d. fig12)
```

### 10.2 Environment & Dependencies

**Python Version:** `3.13.16` (Google Colab Runtime)

**Main Libraries & Versions:**
```text
numpy==2.4.6
pandas==2.2.3
scikit-learn==1.6.1
matplotlib==3.10.0
seaborn==0.13.2

# Deep Learning Framework
tensorflow==2.21.0

# Additional libraries (NLP, dataset loader & demo app)
nltk==3.10.4
kagglehub==1.0.3
openpyxl==3.1.5
streamlit>=1.38.0
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (misal 42) di semua library
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning
- [x] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| **Nama / NIM** | 1. Dava Febri Wardana / 244311039<br>2. Kunni Sofa Rahmayani / 244311046 |
| **Judul ide** | Klasifikasi Teks Berita Provokatif (*Clickbait*) dan Disinformasi Politik Viral di Indonesia Menggunakan Pendekatan *Machine Learning* dan *Deep Learning* |
| **SDG & target yang dipilih** | **SDG 16** – Perdamaian, Keadilan, dan Kelembagaan yang Tangguh; **Target 16.10** – Menjamin akses publik terhadap informasi dan melindungi kebebasan mendasar, sesuai dengan peraturan nasional dan kesepakatan internasional. |
| **Masalah nyata yang diangkat** | Isu politik viral yang berlarut-larut di Indonesia (misalnya polemik keaslian ijazah tokoh publik dan adu klaim antar-tokoh) sering dimanfaatkan akun atau situs tidak bertanggung jawab untuk membuat judul dan narasi provokatif/manipulatif, sehingga masyarakat kesulitan membedakan berita jurnalistik akurat dari disinformasi. |
| **Tugas ML (Target & jenis tugas)** | **Supervised Learning – Klasifikasi Biner**. **Target ($Y$)**: Label kategori diskret `0 = Fakta / Berita Jurnalistik Informatif` vs `1 = Hoaks / Teks Provokatif`. |
| **Objective & metrik utama** | **Objective (Loss):** *Binary Cross-Entropy Loss* (Logistic Regression & Neural Network) dan *Hinge Loss* (SVM). **Metrik Utama:** *F1-Score*, *Accuracy*, *Precision*, *Recall*, dan *ROC-AUC*. |
| **Dataset (sumber, URL, ukuran, jenis data)** | **Sumber:** Kaggle (*Indonesian Fact and Hoax Political News* — 4 file versi *cleaned*: CNN, Kompas, Tempo, TurnBackHoax). **URL:** `[https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news)`. **Ukuran:** `31.353` baris mentah (`30.909` baris bersih, `32,01 MB`). **Jenis Data:** Data Teks (*Text*). |
| **Rencana tiga model (baseline / advanced / deep learning)** | 1. **Baseline:** *Logistic Regression* (TF-IDF).<br>2. **Advanced:** *Support Vector Machine (Kernel SVM – RBF)*.<br>3. **Deep Learning:** *Neural Network Sederhana* (`Embedding + GlobalAveragePooling1D + 2 Dense Hidden Layers + Dropout`). |
| **Risiko & pertimbangan etika (bias, privasi)** | (1) *Label noise* akibat subjektivitas pelabelan isu politik. (2) *Overfitting* nama tokoh dan identitas media — dimitigasi dengan penghapusan tag media, *entity masking* (`tokohpublik`), dan regularisasi. (3) Dampak *false positive/negative* — model hanya digunakan sebagai penyaringan awal. (4) Privasi — hanya memakai dataset berita publik. |
| **Referensi awal (minimal 2)** | 1. Saputri, M. S., Mahendra, R., & Adriani, M. (2018). Emotion classification on Indonesian Twitter dataset. *Proceedings of IALP*, 90–95.<br>2. Wilie, B., et al. (2020). IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding. *Proceedings of AACL-IJCNLP*, 843–857. |

**Kriteria persetujuan dosen:**
- [x] Ide berasal dari mahasiswa dan tidak duplikat
- [x] Selaras jelas dengan satu SDG dan targetnya
- [x] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [x] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [x] Layak untuk tiga model termasuk deep learning dalam 6 minggu
