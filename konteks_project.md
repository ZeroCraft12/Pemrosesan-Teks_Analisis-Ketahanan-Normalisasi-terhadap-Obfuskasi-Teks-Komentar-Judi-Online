# KONTEKS PROYEK AKHIR: PEMROSESAN TEKS (S1 SAINS DATA - UNESA)

## 1. Identitas & Judul Resmi Proyek
- **Judul Final:** Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring: Komparasi TF-IDF N-Gram, FastText-BiLSTM, dan IndoBERT
- **Mata Kuliah:** Pemrosesan Teks (Kode: 4920202030, Semester Gasal 2026/2027)
- **Sumber Data Utama:** Komentar Video YouTube Indonesia (Multi-Domain: Gaming Esports, Sepak Bola/Podcast Olahraga, Politik/Berita Live, Kuliner/Hiburan)
- **Sumber Data Evaluasi Tambahan:** External Test Set kecil (200–300 komentar dari platform sosial media lain seperti X/TikTok) khusus untuk uji generalisasi lintas platform (*cross-platform generalization*) pada tahap evaluasi akhir.

---

## 2. Latar Belakang, Urgensi & Bukti Empiris Awal
Bot promosi judi daring (*judol*) di kolom komentar YouTube secara aktif melakukan **Adversarial Text Obfuscation** (manipulasi karakter dan morfologi kata secara sengaja) untuk menghindari filter kata kunci platform dan memecah tokenisasi model NLP standar.

Berdasarkan uji kelayakan awal (`uji_kelayakan_judol.csv`, $N = 2.632$ komentar dari 20 video), ditemukan 5 fenomena empiris nyata yang menjadi fondasi teknis proyek ini:
1. **Unicode Styling & Enclosed Alphanumerics:** Penggunaan *Mathematical Bold Italic* (`❤️ 𝑴0𝑵𝑨4𝑫 ❤︎`) dan *Squared Latin Capital* (`di🄿🅄🄻🄰🅄777`).
2. **Cross-Alphabet Homoglyphs:** Penggunaan huruf Sirilik Rusia (`Я` pada `𝐷𝑂Я𝑨77`) dan Yunani (`τ` pada `pasτi`) yang tidak dapat diselesaikan hanya dengan `unicodedata.normalize('NFKD')`.
3. **Obfuskasi Morfologi CamelCase & Penggabungan Kata Tanpa Spasi:** Penempelan prefiks/kata sifat ke nama situs (`diPulau777`, `MantappPulau777`, `BandarPulau777`, `GAmpangMenang MainDiPuLau777`) yang menyebabkan ledakan *Out-of-Vocabulary* (OOV) dan *sparsity* pada representasi kata diskrit (BoW/TF-IDF).
4. **Spasi Tak Beraturan & Pemenggalan Suku Kata:** Penulisan seperti `P u  l a u7  7 7`, `PU L AU 7 7 7`, dan `PU LA U777` yang menembus Regex sederhana.
5. **Ambiguitas Semantik & False Positive Kontekstual (*Semantic Hijacking*):**
   - Kata slang sepak bola/gaming yang sah seperti `"gacor"` (*"pemain Inggris biar makin gacor"*) dan `"menang"`.
   - Nama entitas sah berakhiran angka seperti kanal `"Sport77"` yang salah terdeteksi oleh aturan Regex murni.
   - Karakter *Zero-Width Space* (`U+200B`) bawaan fitur *reply* `@username` YouTube dan *font* gaya pengguna normal (`𝙂𝙖𝙠 𝙨𝙞𝙖²`, `𝙏𝙤𝙭𝙞𝙘`).

---

## 3. Rumusan Masalah & Hipotesis Eksperimen
1. Seberapa besar peningkatan ketahanan (*robustness*) kinerja deteksi komentar judi daring (diukur dengan *F1-Score* dan *Matthews Correlation Coefficient* / MCC) ketika **Pipa Normalisasi Morfologi-Unicode 4 Lapis** diterapkan dibandingkan teks mentah (*Raw* vs *Normalized*)?
2. Menjawab prinsip *"Penanganan derau (noise) di level praproses vs di level model"*: Bagaimana perbandingan kinerja 3 generasi representasi teks & model—**TF-IDF (Word + Char N-Gram) + SVM/MLP**, **FastText Sub-Word + Bi-LSTM (dilatih dari scratch)**, dan **Fine-Tuned IndoBERT (Transformer)**—pada kondisi teks terobfuskasi?
3. Bagaimana *trade-off* antara performa deteksi (F1/MCC) dengan efisiensi sumber daya produksi (*Deployment Metrics*: latensi inferensi per komentar, penggunaan RAM/CPU, dan VRAM GPU)?
4. Bagaimana peta modus operasional bot judi daring yang tertangkap (analisis topik & klasterisasi pada komentar positif judol) serta pergeseran vektor semantik (*semantic hijacking*) kata-kata umum?

---

## 4. Pemetaan Wajib Kurikulum RPS & Materi Kuliah (Drive Folder `pemteks`)
Seluruh skrip, eksperimen, dan narasi laporan wajib merujuk dan mengintegrasikan materi resmi berikut:
- **Minggu 1 (`01_Linguistics.pdf`):** Level linguistik (Fonem/Fonetik pada plesetan `gachor`/`jepey`, Morfologi pada penggabungan `MantappPulau777`, Sintaksis, Semantik, Pragmatik) serta filosofi bahasa *Wittgenstein's Language Games (Meaning is Use)* untuk menjelaskan pergeseran makna kata `"gacor"`/`"pulau"`.
- **Minggu 2 (`02_String, Regex, and Text Visualization.pdf`):** Representasi karakter ASCII vs Unicode *Code Point*, operasi string, modul `re` (`re.sub`, `re.findall`, `re.search`), serta visualisasi teks (*Word Cloud*, distribusi n-gram, grafik pola obfuskasi).
- **Minggu 3 (`03_Web Scraping.pdf`):** Penggalian data otomatis dari YouTube via protokol HTTP/API internal (`yt-dlp` / `youtube-comment-downloader`), dokumentasi status HTTP & pencatatan log sumber URL.
- **Minggu 4 (`04_Text Preprocessing.pdf`):** Perbandingan *Basic Preprocessing* (HTML, URL, lowercase, tanda baca, emoji, stopwords) vs *Domain-Specific Advanced Normalization* (Unicode NFKD, Homoglyph mapping, Regex spasi/leetspeak, pemecahan CamelCase, *chat words conversion*, dan *stemming* bahasa Indonesia).
- **Minggu 5 (`05_Feature Engineering...pdf`):** Masalah *high dimensionality* dan *sparsity* pada One-Hot Encoding/BoW, serta implementasi **TF-IDF Word & Character N-Gram** (perhatikan parameter `smooth_idf=True`).
- **Minggu 6 (`06_Feature Engineering...pdf`):** Representasi *Dense Vector* ($X \in \mathbb{R}^{T \times d}$). Pelatihan **FastText** (*sub-word character n-grams* 3–5 gram) pada korpus komentar untuk mengatasi OOV & morfologi aglutinatif, serta mengantisipasi kelemahan FastText (risiko kemiripan karakter pada kata berbeda seperti `sport77` vs `pulau777`).
- **Minggu 7 (`07_Text Similarity.pdf`):** *Lexical Similarity* (*Levenshtein Distance*, *Jaccard*, *Cosine Similarity*) untuk mendeteksi varian plesetan fonetik terhadap kamus judol & *Semantic Similarity* berbasis *embedding* untuk visualisasi *semantic hijacking*.
- **Minggu 8 & 9 (`08_Text Clustering.pdf` & `09_Topic Modeling.pdf`):** Penerapan **Text Clustering** (*K-Means / Hierarchical / DBSCAN*) dan **Latent Dirichlet Allocation (LDA)** khusus pada himpunan komentar berlabel Judol untuk memetakan klaster modus bot (misal: testimoni palsu, promosi nama situs murni, modus sapaan natural).
- **Materi Tambahan (`Pemteks_Materi_Tambahan.pdf`):**
  - Arsitektur Jaringan Saraf Tiruan: **MLP** (*baseline* linier), **Bi-LSTM** (*Cell State*, *Forget Gate*, *Update Gate* — dilatih dari nol), dan **Transformer (IndoBERT)** (*fine-tuning*).
  - Validasi & Optimasi: *Stratified K-Fold Cross Validation* ($K=5$) dan *Hyperparameter Tuning* (*learning rate*, *batch size*, *hidden units*, *dropout*).
  - Evaluasi Ketidakseimbangan Data (*Data Imbalance*): *Confusion Matrix*, *Precision*, *Recall*, *F1-Score (Macro & Positif)*, dan **Matthews Correlation Coefficient (MCC)**.
  - *Error Analysis* (bedah kasus *False Positive* & *False Negative*) dan *Deployment Production Metrics* (Latensi ms/sampel, CPU/DRAM, GPU/VRAM, *Throughput*).

---

## 5. Rancangan Pipa Kerja (*End-to-End Pipeline*)

### Tahap A: Pengumpulan Data Mentah (*Raw Data Immutability*)
- **Prinsip Ketat:** Dataset mentah (`data/raw/raw_youtube_comments.csv`) **HARUS 100% UTUH**—dilarang keras melakukan *cleaning*, normalisasi, atau *cherry-picking* (membuang komentar normal secara selektif) saat *scraping*.
- Deduplikasi saat *scraping* hanya dilakukan berdasarkan `comment_id` unik (teks komentar yang identik dari akun bot berbeda wajib dipertahankan karena merupakan karakteristik autentik serangan spam).
- Log metadata setiap video yang di-*scrape* (URL, `video_id`, `channel_name`, `domain_category`, `publish_date`, `scrape_timestamp`, `total_comments_fetched`) wajib dicatat terpisah di `data/raw/source_videos_log.csv`.

### Tahap B: Pelabelan Semi-Otomatis (*Human-in-the-Loop*)
1. Dari $\ge 20.000$ komentar mentah, ambil sampel terstratifikasi + seluruh kandidat dari penyaringan awal (*Regex* + *Levenshtein Similarity*) untuk membentuk *working dataset* sebesar **4.000 – 6.000 komentar**.
2. Jalankan *Pre-labeling* menggunakan **LLM Zero-Shot Labeling** (dengan *prompt* definisi ketat membedakan promosi judol vs slang bola/gaming sah).
3. Ekspor ke format JSON/CSV untuk validasi final manual (*Human-in-the-Loop*) di **Label Studio** guna membangun *Gold Standard Dataset* tanpa *data leakage* (tidak melabeli secara sirkular hanya dari Regex).

### Tahap C: Pipa Normalisasi Morfologi-Unicode 4 Lapis (Baseline vs Proposed)
- **Skenario 1 (`Raw / Minimal`):** Teks asli hanya melalui pembersihan teknis minimal (*whitespace* & `Zero-Width Space` `U+200B`) tanpa normalisasi obfuskasi.
- **Skenario 2 (`Proposed 4-Layer Morphology-Unicode Normalization`):**
  1. **Lapis 1 (Zero-Width & Unicode NFKD):** Hapus karakter tak kasatmata (`U+200B`–`U+200D`, `U+FEFF`), jalankan `unicodedata.normalize('NFKD')` + *strip combining marks* untuk memulihkan *Mathematical Alphanumeric* & *Enclosed Alphanumerics* (`🄿🅄🄻🄰🅄` $\rightarrow$ `PULAU`).
  2. **Lapis 2 (Cross-Alphabet Homoglyph Mapping):** Kamus eksplisit pemetaan karakter Sirilik, Yunani, dan simbol mirip Latin ke ASCII standar (`Я` $\rightarrow$ `r`, `τ` $\rightarrow$ `t`, `α` $\rightarrow$ `a`, `е` $\rightarrow$ `e`, `о` $\rightarrow$ `o`, dll.).
  3. **Lapis 3 (Morphological Space-Merge, CamelCase Split & Context-Aware Leetspeak):**
     - Menggabungkan pola huruf terpisah spasi 1–2 karakter (`P u  l a u 7 7 7`, `PU LA U777` $\rightarrow$ `pulau777`).
     - Memecah penempelan *CamelCase* & kata depan (`diPulau777` $\rightarrow$ `di pulau777`, `MantappPulau777` $\rightarrow$ `mantap pulau777`).
     - *Context-Aware Leetspeak:* Mengubah angka di dalam kata (`M0NA4D` $\rightarrow$ `mona4d` / `g4c0r` $\rightarrow$ `gacor`) **tanpa** merusak angka di akhir nama situs (`777`, `4D`, `88`) dan menjaga *whitelist* entitas umum (`sport77`).
  4. **Lapis 4 (Standard & Phonetic Cleaning):** Normalisasi huruf berulang (`gedeee` $\rightarrow$ `gede`), konversi singkatan/fonetik dasar, *casefolding*, dan evaluasi *stopword/stemming* (diuji dampaknya agar tidak menghapus sinyal spam).

### Tahap D: Matriks Eksperimen Ablasi (2 x 3 Benchmark)
Semua model dievaluasi dengan *Stratified 5-Fold Cross Validation* (split identik di seluruh model, *random seed* terkunci `42`):
| Skenario Input | Model 1 (Sparse Lexical) | Model 2 (Sub-Word Neural - Scratch) | Model 3 (Contextual Transformer) |
| :--- | :--- | :--- | :--- |
| **Raw Text** | TF-IDF (Word + Char 3-5 Gram) + Linear SVM & MLP | Custom FastText + Bi-LSTM | Fine-Tuned `indobenchmark/indobert-base-p1` |
| **Normalized (4-Layer)** | TF-IDF (Word + Char 3-5 Gram) + Linear SVM & MLP | Custom FastText + Bi-LSTM | Fine-Tuned `indobenchmark/indobert-base-p1` |

### Tahap E: EDA Dua Tahap, Analisis Lanjutan & Evaluasi Produksi
- **EDA Tahap 1 (Pre-processing):** Distribusi panjang teks, frekuensi jenis obfuskasi (Unicode vs Homoglyph vs Spasi vs CamelCase), persentase penurunan *Out-of-Vocabulary* (OOV) dan ukuran *vocabulary* sebelum vs sesudah normalisasi.
- **EDA Tahap 2 (Feature Engineering):** Visualisasi reduksi dimensi (t-SNE / UMAP) dari *FastText Embedding* untuk memperlihatkan fenomena *Semantic Hijacking* (pergeseran vektor `"pulau"`, `"gacor"`, `"rezeki"` mendekati `"jp"`, `"wd"`, `"mona4d"`).
- **Pemetaan Modus Bot (Unsupervised):** Menjalankan **LDA** (evaluasi *Coherence Score* $C_v$) dan **Clustering (K-Means/DBSCAN + Silhouette Score)** khusus pada himpunan komentar Judol.
- **Evaluasi Produksi & Uji Lintas Platform:** Mencatat metrik latensi (ms/komentar), RAM, VRAM, dan *throughput* tiap model, serta menguji model terbaik pada *External Test Set* (200–300 komentar non-YouTube).

---

## 6. Struktur Direktori Standar Proyek
```text
project_pemteks_judol/
├── konteks_projek.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── raw_youtube_comments.csv      # 100% mentah, IMMUTABLE
│   │   ├── source_videos_log.csv         # Log URL, channel, domain, jumlah komen
│   │   └── scraping_checkpoint.json      # Checkpoint resume & statistik kuota
│   ├── interim/
│   │   ├── prelabeled_llm_candidates.csv # Hasil pre-labeling LLM + similarity
│   │   └── normalized_dataset.csv        # Hasil pipa normalisasi 4 lapis
│   └── processed/
│       ├── gold_standard_labeled.csv     # Hasil validasi Label Studio
│       └── external_test_set.csv         # 200-300 data uji lintas platform
├── src/
│   ├── 01_scrape_youtube_raw.py          # Skrip panen data raw & snowball
│   ├── 02_normalization_pipeline.py      # Modul 4-Layer Morphology-Unicode
│   ├── 03_prelabeling_llm.py             # Skrip bantuan LLM Zero-Shot
│   ├── 04_eda_visualizations.py          # EDA Tahap 1 & Tahap 2
│   ├── 05_train_tfidf_models.py          # TF-IDF Word/Char + SVM & MLP
│   ├── 06_train_fasttext_bilstm.py       # Custom FastText + Bi-LSTM (PyTorch/TF)
│   ├── 07_train_indobert.py              # Fine-tuning IndoBERT + Resource Monitor
│   └── 08_lda_clustering_error.py        # LDA, Clustering, & Error Analysis
├── outputs/
│   ├── figures/                          # Grafik resolusi tinggi (300 DPI) untuk laporan
│   ├── metrics/                          # JSON/CSV hasil 5-Fold CV, MCC, F1, Latensi
│   └── models/                           # Bobot & konfigurasi model terbaik
└── docs/                                 # Draf laporan (maks 15 hal, Open Sans 11pt, APA)