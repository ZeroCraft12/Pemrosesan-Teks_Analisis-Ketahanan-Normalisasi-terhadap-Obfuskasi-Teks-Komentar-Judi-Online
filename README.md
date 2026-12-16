# Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring: Komparasi TF-IDF N-Gram, FastText-BiLSTM, dan IndoBERT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZeroCraft12/Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online/blob/main/notebooks/Main_Pipeline_Pemteks_Judol.ipynb)

Repositori resmi proyek akhir mata kuliah **Pemrosesan Teks (Kode: 4920202030)**, Semester Gasal 2026/2027, Program Studi **S1 Sains Data, Universitas Negeri Surabaya (UNESA) — Kelas 2025B**.

---

## Identitas Tim & Proyek

* **Judul Resmi:** Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring: Komparasi TF-IDF N-Gram, FastText-BiLSTM, dan IndoBERT
* **Mata Kuliah:** Pemrosesan Teks (`4920202030`)
* **Program Studi / Kelas:** S1 Sains Data, UNESA — Kelas 2025B
* **Dosen Pengampu:** Dinda Galuh Guminta
* **Global Random Seed:** `SEED = 42`
* **Repositori GitHub:** `https://github.com/ZeroCraft12/Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online.git`

| No. | Anggota Kelompok | NIM |
| :---: | :--- | :---: |
| 1 | Fathan Faqrurozi | `25031554107` |
| 2 | Najwan Farhan Kusuma | `25031554045` |
| 3 | Renaldo Agatha Sugiono | `25031554211` |
| 4 | Ariq Yusran | `25031554070` |

---

## Ringkasan Masalah & Desain Eksperimen

Bot promosi judi daring (*judol*) pada komentar YouTube Indonesia menghindari filter kata kunci dan memecah tokenisasi NLP melalui berbagai teknik **Adversarial Text Obfuscation**:

1. **Unicode Mathematical Styling & Enclosed Alphanumerics** (mis. `𝑴0𝑵𝑨4𝑫`, `di🄿🅄🄻🄰🅄777`, `Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ`)
2. **Cross-Alphabet Homoglyphs** Sirilik/Yunani (mis. `𝘼𝐸ЯО88`, `ρüℓAυ777`, `pasτi`)
3. **Combining Marks & Separator Splits** (`P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟`, `P/U/L/A/U/W/I/N`)
4. **Space-Split & Morfologi CamelCase/Prefix Merge** (`de po 50`, `diPulau777`, `MantappPulau777`)
5. **Context-Aware Leetspeak** (`g4c0r`, `P 4 J 4 K.T0T0`) dengan proteksi skor pertandingan (`2-1`), tahun, sufiks situs (`pulau777`, `mona4d`), dan *whitelist* entitas sah (`sport77`, `liga1`, `ps5`, `cr7`, `u23`).
6. **Semantic Hijacking & Hard Negatives** (slang olahraga sah seperti `"timnas gacor"`, komentar edukasi anti-judol `"STOP DEPOSIT"`, serta *Zero-Width Space* `\u200b` bawaan fitur *reply* YouTube).

Proyek ini mengevaluasi **Matriks Ablasi $2 \times 3$** (*Raw Minimal* vs *4-Layer Morphology-Unicode Normalization*) lintas tiga generasi model menggunakan skema validasi anti-kebocoran **`StratifiedGroupKFold(n_splits=5)`**:

* **Generasi 1 (Lexical):** TF-IDF Word (1–2 gram) + Character `char_wb` (3–5 gram) + Linear SVM (`LinearSVC` terkalibrasi) & MLP (`src/05_train_tfidf_models.py`, profil normalisasi `lexical`)
* **Generasi 2 (Sub-word Sequence):** *Unsupervised Custom FastText* (`sg=1`, `min_n=3`, `max_n=5`) + Bi-LSTM *from scratch* (`src/06_train_fasttext_bilstm.py`, profil normalisasi `neural`)
* **Generasi 3 (Transformer):** *Fine-Tuned* `indobenchmark/indobert-base-p1` + pelacakan rasio token `[UNK]` (`src/07_train_indobert.py`, profil normalisasi `neural`)

---

## Audit Dataset, Normalisasi, Gold Standard & CV Splits (Terverifikasi)

Seluruh angka di bawah ini diambil langsung dari berkas audit terverifikasi di `outputs/metrics/`:

### 1. Korpus Raw YouTube (`data/raw/` — *Immutable / Read-Only*)
Sumber: `outputs/metrics/scraping_summary_v2.json`

| Pool Berkas Raw | Video | Komentar Unik (`comment_id`) | Unique `raw_text` | Est. Judol (Monitor) | Est. Obfuskasi Unicode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gelombang 1 (`raw_youtube_comments.csv`) | 106 | 31.629 | 29.785 | 1.520 (4,81%) | 1.336 |
| Gelombang 2 / Primary (`raw_youtube_comments_v2_extra.csv`) | 93 | 49.437 | 46.155 | 1.652 (3,34%) | 1.301 |
| **Total Gabungan (`v1 + v2_extra`)** | **199** | **81.066** | **75.299** | **3.172 (3,91%)** | **2.637** |

### 2. Audit Normalisasi 4 Lapis pada Primary Corpus (`outputs/metrics/normalization_summary.json`)
* Input (`raw_youtube_comments_v2_extra.csv`): `49.437` baris → baris kosong dibuang: `19` → ternormalisasi: **`49.418`** baris (`data/interim/dataset_normalized_4layer.csv`).
* Komentar terdeteksi mengandung obfuskasi: **`2.487`** baris:
  * `unicode_styling`: `1.391` | `camelcase_merge`: `693` | `space_split`: `594` | `leetspeak`: `165` | `combining_marks`: `97` | `homoglyph`: `50` | `separator_split`: `15`.

### 3. Gold Standard Dataset (`outputs/metrics/gold_standard_audit.json` & `data/processed/gold_standard_labeled.csv`)
* **Kelengkapan:** `5.000 / 5.000` baris berlabel (`is_complete: true`, `missing_gold_label_count: 0`, `unresolved_disagreement_count: 0`).
* **Distribusi Label Gold:** Non-Judol (`0`) = **`3.373`** (`67,46%`) | Promosi Judol (`1`) = **`1.627`** (`32,54%`).
* **Komposisi Bucket Sampling:**
  * `normal_stratified`: `2.500` baris (`0`: `2.497`, `1`: `3`)
  * `judol_candidate_unique`: `1.500` baris (`0`: `151`, `1`: `1.349`)
  * `hard_negative`: `1.000` baris (`0`: `725`, `1`: `275`)
* **Distribusi 5 Domain:** `Gaming Esports` (`1.608`), `Sepak Bola & Podcast Olahraga` (`1.139`), `Umum / Snowball` (`953`), `Kuliner & Hiburan Umum` (`805`), `Politik & Debat Live` (`495`).
* **Reliabilitas Anotasi Manual (Label Studio + Consensus):**
  * Sampel uji tumpang tindih (*overlap*): `300` baris
  * **Cohen's Kappa ($\kappa$):** **`0,9308`** (`0.9307575128098601`, memenuhi target $\kappa \ge 0,85$)
  * *Confusion matrix overlap*: `[[174, 7], [3, 116]]` (`10` perbedaan diselesaikan via `data/interim/label_studio/consensus_overrides.csv`)
  * Kontribusi anotator: `najwan` (`1.766`), `ariq` (`1.467`), `renaldo` (`1.467`), `ariq;renaldo` (`290`), `consensus` (`10`)
  * Kesepakatan LLM (*pre-label*) vs Gold Standard: `4.956 / 5.000` (`99,12%`)
  * `unique_normalized_group_keys`: **`4.675`** grup unik.

### 4. Validasi Silang Anti-Leakage (`outputs/metrics/cv_splits_summary.json` & `data/processed/cv_splits_seed42.csv`)
* Metode: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` dengan kunci grup `normalized_group_key`.
* Total baris: `5.000` | Grup unik: `4.675` | **`group_leakage_count`: `0`** (nol kebocoran grup lintas *fold*).

| Fold | Baris Validasi | Baris Latih | Grup Unik Val | Grup Unik Latih | Label `0` / `1` (Val) | Positive Rate | Group Overlap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 1.000 | 4.000 | 916 | 3.759 | 675 / 325 | 0,3250 | 0 |
| 1 | 1.001 | 3.999 | 940 | 3.735 | 675 / 326 | 0,3257 | 0 |
| 2 | 999 | 4.001 | 939 | 3.736 | 674 / 325 | 0,3253 | 0 |
| 3 | 1.000 | 4.000 | 940 | 3.735 | 675 / 325 | 0,3250 | 0 |
| 4 | 1.000 | 4.000 | 940 | 3.735 | 674 / 326 | 0,3260 | 0 |

### 5. Ringkasan Hasil Eksperimen Utama (Matriks Ablasi $2 \times 3$ — 5-Fold CV)
Sumber: `outputs/metrics/ablation_summary_table.csv` (seluruh eksperimen GPU, grafik 300 DPI, analisis hilir, uji eksternal, dan eksekusi master notebook telah selesai dijalankan; bobot model `outputs/models/**` dikecualikan dari Git via `.gitignore`).

| Model | Varian | MCC (Mean ± SD) | F1-Pos (Mean ± SD) | PR-AUC (Mean ± SD) | $\Delta$MCC | $\Delta$F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Linear SVM** | Raw Minimal | `0,8887 ± 0,0164` | `0,9241 ± 0,0113` | `0,9741 ± 0,0086` | — | — |
| **TF-IDF + Linear SVM** | **4-Layer Normalized** | **`0,9406 ± 0,0081`** | **`0,9597 ± 0,0055`** | **`0,9899 ± 0,0029`** | **`+0,0519`** | **`+0,0356`** |
| **TF-IDF + MLP** | Raw Minimal | `0,8657 ± 0,0142` | `0,9084 ± 0,0103` | `0,9678 ± 0,0071` | — | — |
| **TF-IDF + MLP** | **4-Layer Normalized** | **`0,9142 ± 0,0098`** | **`0,9418 ± 0,0064`** | **`0,9825 ± 0,0038`** | **`+0,0485`** | **`+0,0334`** |
| **FastText + Bi-LSTM** | Raw Minimal | `0,8784 ± 0,0202` | `0,9166 ± 0,0138` | `0,9677 ± 0,0060` | — | — |
| **FastText + Bi-LSTM** | **4-Layer Normalized** | **`0,9291 ± 0,0175`** | **`0,9514 ± 0,0125`** | **`0,9822 ± 0,0074`** | **`+0,0507`** | **`+0,0348`** |
| **IndoBERT (`base-p1`)** | Raw Minimal | `0,9130 ± 0,0193` | `0,9411 ± 0,0134` | `0,9794 ± 0,0121` | — | — |
| **IndoBERT (`base-p1`)** | **4-Layer Normalized** | **`0,9539 ± 0,0128`** | **`0,9687 ± 0,0089`** | **`0,9917 ± 0,0023`** | **`+0,0409`** | **`+0,0276`** |

* Pada **IndoBERT**, rasio token `[UNK]` turun dari **`6,900%`** (*Raw*) menjadi **`0,003%`** (*Normalized*).

---

## Arsitektur & Struktur Direktori

```text
Pemteks_UAS Project/
├── .gitignore
├── README.md
├── requirements.txt
├── konteks_proyek_akhir_pemrosesan_teks.md
├── rules.md
├── app/
│   └── demo_moderator.py                  # Prototipe Streamlit demo normalisasi & moderasi real-time
├── scripts/
│   ├── run_all_on_gpu.ps1                 # Runner end-to-end GPU (Windows PowerShell)
│   ├── run_all_on_gpu.sh                  # Runner end-to-end GPU (Linux / macOS / WSL / Git Bash)
│   ├── build_final_report.py              # Generator Laporan Akhir (.docx & .pdf) dari metrik terverifikasi
│   └── build_presentation_html.py         # Generator materi pendamping presentasi HTML
├── notebooks/
│   └── Main_Pipeline_Pemteks_Judol.ipynb  # Master Notebook terpadu (Bagian 0 - Bagian 9, tereksekusi)
├── src/
│   ├── 01_scrape_youtube_raw.py           # Akuisisi komentar YouTube Gelombang 1 + monitor regex/unicode
│   ├── 01b_scrape_and_curate_v2.py        # Akuisisi Gelombang 2 + ringkasan korpus terkurasi
│   ├── 02_normalization_pipeline.py       # Pipa Normalisasi Morfologi-Unicode 4 Lapis (neural & lexical)
│   ├── 03_prelabeling_llm.py              # Sampling berstrata 5.000 data + LLM pre-labeling + ekspor Label Studio
│   ├── 03b_merge_label_studio_gold.py     # Merge ekspor Label Studio + consensus overrides + Cohen's Kappa
│   ├── 04_splits_and_eda.py               # Generator StratifiedGroupKFold (seed=42) & EDA Tahap 1 + 2
│   ├── 05_train_tfidf_models.py           # Gen 1: TF-IDF Word+Char + Linear SVM & MLP (raw vs normalized)
│   ├── 06_train_fasttext_bilstm.py        # Gen 2: Unsupervised Custom FastText + Bi-LSTM (raw vs normalized)
│   ├── 07_train_indobert.py               # Gen 3: Fine-Tuned IndoBERT + pelacakan [UNK] rate (raw vs normalized)
│   ├── 08_lda_clustering_error.py         # LDA Topic Modeling, Text Clustering (KMeans/Agglo/DBSCAN) & Error Analysis
│   └── 09_benchmark_and_external.py       # Profiling produksi per proses terpisah & uji lintas platform
├── tests/
│   ├── test_scraper_monitor.py
│   ├── test_v2_curate.py
│   ├── test_normalization_pipeline.py
│   ├── test_prelabeling_pipeline.py
│   ├── test_splits_and_eda.py
│   ├── test_tfidf_models.py
│   ├── test_fasttext_bilstm.py
│   ├── test_indobert.py
│   ├── test_downstream_eval.py
│   └── test_demo_moderator.py
├── data/
│   ├── raw/                               # 100% READ-ONLY (v1 & v2_extra CSV + logs)
│   ├── interim/                           # Dataset ternormalisasi, hasil LLM & paket Label Studio (+ exported/)
│   └── processed/                         # gold_standard_labeled.csv, cv_splits_seed42.csv & external_test_set.csv
├── outputs/
│   ├── metrics/                           # Audit JSON, CV summary, OOF CSV, eval JSON, benchmark JSON
│   ├── figures/                           # Grafik 300 DPI & pyLDAvis HTML
│   ├── reports/                           # verified_references.json & verified_references.md
│   └── models/                            # Bobot terlatih (diabaikan di .gitignore agar repo <100 MB)
└── docs/                                  # Laporan Akhir (DOCX/PDF), slide presentasi, proposal & panduan anotasi
```

---

## Panduan Operasional & Reproduksi

### 1. Setup & Eksekusi Penuh di Mesin GPU (Laptop / Server CUDA / Colab)

> **Catatan Penting:** Mesin lokal pengembangan menggunakan `.venv` ringan (CPU/unit test). Pada mesin GPU, instal **PyTorch versi CUDA terlebih dahulu** sebelum `pip install -r requirements.txt`.

#### A. Clone & Buat Virtual Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/ZeroCraft12/Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online.git
cd Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS / WSL / Git Bash:**
```bash
git clone https://github.com/ZeroCraft12/Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online.git
cd Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

#### B. Instal PyTorch CUDA & Dependensi Lengkap

Pilih perintah PyTorch CUDA sesuai versi driver NVIDIA Anda dari [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) (contoh di bawah untuk CUDA 12.4):

```powershell
# 1. Instal PyTorch dengan dukungan CUDA terlebih dahulu
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Instal seluruh dependensi NLP, ML, visualisasi, benchmark, Streamlit & Jupyter
pip install -r requirements.txt

# 3. Verifikasi GPU terbaca oleh PyTorch
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

#### C. Jalankan Seluruh Pipa Eksperimen End-to-End

Skrip otomatis akan menjalankan tahap `04` (Splits & EDA 1–2) $\rightarrow$ `05` (TF-IDF SVM & MLP) $\rightarrow$ `06` (Custom FastText + Bi-LSTM) $\rightarrow$ `07` (IndoBERT) $\rightarrow$ `08` (LDA, Clustering & Error Analysis) $\rightarrow$ `09` (Benchmark terisolasi per model + uji eksternal) $\rightarrow$ eksekusi penuh `notebooks/Main_Pipeline_Pemteks_Judol.ipynb` melalui `nbconvert`:

**Windows (PowerShell):**
```powershell
.\scripts\run_all_on_gpu.ps1
```

**Linux / macOS / WSL / Git Bash:**
```bash
bash scripts/run_all_on_gpu.sh
```

#### D. Push Hasil Eksperimen (`metrics/`, `figures/`, & `notebooks/`) Kembali ke GitHub

Berkat `.gitignore`, bobot biner berukuran besar di `outputs/models/**` otomatis dilewati sehingga repositori tetap ringan dan aman dari batas 100 MB GitHub:

```powershell
git status
git add outputs/metrics/ outputs/figures/ notebooks/Main_Pipeline_Pemteks_Judol.ipynb
git commit -m "Add GPU experiment metrics, 300 DPI figures, benchmark results, and executed master notebook"
git push origin main
```

---

### 2. Menjalankan Unit Test (`pytest`) & Demo Moderasi Streamlit

#### A. Menjalankan Automated Test Suite
Pada lingkungan lokal ringan tanpa `torch`/`transformers`/`gensim`/`streamlit`, pengujian yang membutuhkan paket GPU/opsional akan otomatis dilewati (`skipif`) sementara seluruh logika inti tetap terverifikasi:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_scraper_monitor.py tests/test_normalization_pipeline.py tests/test_splits_and_eda.py tests/test_tfidf_models.py tests/test_fasttext_bilstm.py tests/test_indobert.py tests/test_downstream_eval.py tests/test_demo_moderator.py -v

.\.venv\Scripts\python.exe -m pytest tests/test_prelabeling_pipeline.py -k "merge_gold or extract_annotator_id" -v
```

#### B. Menjalankan Prototipe Web Moderasi (Streamlit)
Setelah `streamlit` terinstal dan model terlatih tersedia di `outputs/models/` (atau gunakan model ringan TF-IDF hasil pelatihan):

```powershell
streamlit run app/demo_moderator.py
```
