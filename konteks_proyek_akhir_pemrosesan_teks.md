# KONTEKS PROYEK AKHIR: PEMROSESAN TEKS (S1 SAINS DATA — UNESA)

Dokumen ini adalah **Single Source of Truth (SSOT)** dan instruksi operasional lengkap bagi AI Agent (**Antigravity**) dalam merancang, mengimplementasikan, menguji, mengevaluasi, dan mendokumentasikan seluruh pipa eksperimen proyek akhir mata kuliah Pemrosesan Teks.

## 1. Identitas Resmi Proyek & Tim

* **Judul Final:** Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring: Komparasi TF-IDF N-Gram, FastText-BiLSTM, dan IndoBERT
* **Mata Kuliah:** Pemrosesan Teks (Kode: 4920202030, Semester Gasal 2026/2027)
* **Program Studi / Kelas:** S1 Sains Data, Universitas Negeri Surabaya (UNESA) — Kelas 2025B
* **Dosen Pengampu:** Dinda Galuh Guminta
* **Anggota Kelompok:**
  1. Fathan Faqrurozi (25031554107)
  2. Najwan Farhan Kusuma (25031554045)
  3. Renaldo Agatha Sugiono (25031554211)
  4. Ariq Yusran (25031554070)
* **Repositori GitHub Resmi:** `https://github.com/ZeroCraft12/Dataset-Komentar-YouTube-Obfuskasi-Judi-Online.git`
* **Global Random Seed (WAJIB TERKUNCI):** `SEED = 42`
* **Arsitektur Deliverable Kode (WAJIB HYBRID):**
  * **Mesin Modular & Unit Test (`src/*.py` & `tests/*.py`):** Seluruh logika produksi, pipa normalisasi, *training*, *benchmark*, dan pengujian otomatis disimpan dalam modul Python terpisah agar bersih, *reusable*, dan dapat diuji dengan `pytest`.
  * **Etalase Utama Penilaian Dosen (1 Master Notebook):** `notebooks/Main_Pipeline_Pemteks_Judol.ipynb` mengimpor modul dari `src/` dan menyajikan seluruh alur penelitian dari hulu ke hilir yang dipisahkan secara rapi menggunakan *cell* Markdown terstruktur, lengkap dengan tabel, grafik, dan *output* tersimpan untuk dibaca langsung di GitHub/Google Colab.

## 2. Latar Belakang, Urgensi & Pertanyaan Penelitian

### 2.1 Fenomena Empiris (Adversarial Text Obfuscation)

Bot promosi judi daring (*judol*) pada kolom komentar YouTube Indonesia secara aktif memanipulasi ortografi dan morfologi kata untuk mengecoh filter kata kunci platform serta memecah tokenisasi NLP standar (*Out-of-Vocabulary* / OOV dan token `[UNK]` pada *WordPiece*). Lima fenomena empiris utama yang ditemukan langsung di korpus mentah:

1. **Unicode Mathematical Styling & Enclosed Alphanumerics:** Contoh `❤️ 𝑴0𝑵𝑨4𝑫 ❤︎`, `di🄿🅄🄻🄰🅄777`, `Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ`.
2. **Cross-Alphabet Homoglyphs:** Substitusi huruf Sirilik/Yunani yang identik secara visual dengan Latin (misal `Я` dan `О` pada `𝘼𝐸ЯО88`, `ρ` dan `υ` pada `ρüℓAυ777`, `τ` pada `pasτi`) yang **tidak terselesaikan** hanya oleh `unicodedata.normalize('NFKD')`.
3. **Combining Marks, Separator & Fragmentasi Spasi:** Penyisipan *Combining Double Low Line* (`U+035F` pada `P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟`), garis miring (`𝐏/𝐔/𝐋/𝐀/𝐔/𝐖/𝐈/𝐍`), dan spasi tak beraturan (`de po 50`, `PU LA U777`).
4. **Aglutinasi Morfologi & CamelCase Tanpa Spasi:** Penggabungan prefiks/kata sifat dengan nama situs (`MantappPulau777`, `diPulau777`, `diP͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟`) yang memicu ledakan dimensi *sparse* pada TF-IDF.
5. **Pembajakan Semantik (*Semantic Hijacking*) & *Hard Negatives*:**
   * Kata slang komunitas sah: `"gacor"` dan `"menang"` di konteks sepak bola/esports (misal: `"Persib banyak nunggu dan bertahan,, gacornya kalau sudah ketinggalan."`, `"sty udah habis GK gacor..ditimnas"`).
   * Entitas sah berakhiran angka: kanal `"Sport77"`, klub `"Dewa United"`, `"Liga 1"`.
   * Komentar edukasi/anti-judol yang memuat kata pemicu: `"BERENTI BERJUDI STOP DEPOSIT TATAP LAH MASA DEPAN"`.
   * Pengguna biasa yang memakai *font* Unicode gaya (misal: `"𝕂𝕚𝕟𝕘 𝕡𝕖𝕣𝕤𝕚𝕓 𝕤𝕝𝕒𝕝𝕦 𝕣𝕖𝕞𝕠𝕟𝕥𝕒𝕕𝕒..."`) serta *Zero-Width Space* (`U+200B`) bawaan fitur *reply* `@username` YouTube.

### 2.2 Rumusan Masalah & Hipotesis Eksperimen

Proyek ini menjawab secara kuantitatif dilema inti materi perkuliahan: *"Apakah derau (noise) dalam dataset teks lebih efektif ditangani di level praproses atau langsung di level model?"*

1. **Ketahanan Normalisasi (*Robustness*):** Seberapa besar peningkatan metrik *Matthews Correlation Coefficient* (MCC) dan *F1-Score* ($\Delta\text{MCC}, \Delta F_1$) ketika **Pipa Normalisasi Morfologi-Unicode 4 Lapis** diterapkan dibandingkan teks mentah (*Raw* vs *Normalized*)?
2. **Komparasi 3 Generasi Model:** Bagaimana perbandingan kinerja klasifikasi antara **TF-IDF (Word + Char N-Gram) + Linear SVM/MLP**, **Custom FastText + Bi-LSTM (*from scratch*)**, dan **Fine-Tuned IndoBERT** pada komentar terobfuskasi?
3. **Profil Kelayakan Produksi (*Deployment Trade-off*):** Bagaimana perbandingan latensi inferensi (ms/komentar P50/P95), *throughput* (komentar/detik), utilisasi CPU (%), konsumsi RAM/DRAM (MB), GPU VRAM (MB), dan ukuran artefak model (MB) dari ketiga generasi model?
4. **Analisis Hilir & Generalisasi Lintas Platform:** Bagaimana taksonomi modus operasional bot judol berdasarkan **LDA** dan **Text Clustering** (khusus subset positif), bagaimana peta *Semantic Hijacking* pada ruang vektor *embedding*, serta seberapa kuat generalisasi model terbaik pada *External Test Set* (200–300 komentar X/TikTok)?

## 3. Ground Truth Dataset Raw (Audit Terverifikasi — WAJIB BACA)

> **PERINGATAN INTEGRITAS DATA:** Semua file di dalam `data/raw/` bersifat **100% IMMUTABLE (READ-ONLY)**. Dilarang keras mengubah, menimpa, atau menghapus baris pada file mentah. Semua hasil transformasi wajib ditulis ke `data/interim/` atau `data/processed/`.

Di dalam repositori terdapat dua berkas gelombang *scraping* YouTube Comment Section (Top-Level & Reply, urutan `SORT_BY_RECENT`, encoding `utf-8-sig`, 0 korupsi `U+FFFD`, 0 *overlap* `video_id` maupun `comment_id`):

| Berkas Korpus Raw | Video (Log / Aktif) | Kanal | Komentar Unik (`comment_id`) | Est. Judol (Monitor v2) | Est. Obfuskasi (% dari Judol) | Baris `raw_text` Kosong |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary Proposal (`raw_youtube_comments_v2_extra.csv`)** | 93 / 93 | 34 | **49.437** | **1.652** (3,34%) | **1.301** (78,75%) | 19 |
| **Gelombang 1 (`raw_youtube_comments.csv`)** | 106 / 102 | 40 | **31.629** | **1.520** (4,81%) | **1.336** (87,89%) | 3 |
| **Total Gabungan (`v1 + v2_extra`)** | 199 / 195 | 59 | **81.066** | **3.172** (3,91%) | **2.637** (83,13%) | 22 |

### Kebijakan Sumber Data Aktif untuk Pipeline

* **Default Aktif (Sesuai Gambar 2 & Lampiran 3 Proposal Final):** Gunakan `data/raw/raw_youtube_comments_v2_extra.csv` (**49.437** komentar unik, 93 video, 34 kanal, 5 domain) sebagai korpus utama eksperimen.
* **Dukungan Flag Gabungan (`--use-combined`):** Rancang seluruh skrip agar menerima argumen CLI `--input-csv` (atau flag `--use-combined` untuk menggabungkan `v1 + v2_extra` = 81.066 baris) tanpa *hardcoding* path atau angka manual.
* **Catatan Audit Penting:**
  * Angka monitor internal (`1.652` pada `v2_extra` / `3.172` gabungan) **HANYA** indikator estimasi kandidat—**BUKAN** label *ground truth* pelatihan!
  * Duplikat teks lintas `comment_id` dari akun bot berbeda **sengaja dipertahankan** di korpus mentah, namun **WAJIB** dikelompokkan dalam satu grup saat pembagian *fold* (`StratifiedGroupKFold`) agar tidak terjadi *data leakage* antara data latih dan data uji.
  * Baris dengan `raw_text` kosong (`len == 0` atau whitespace murni) wajib di-*drop* secara terdokumentasi pada tahap awal pemrosesan (baik Jalur Raw maupun Jalur 4-Lapis) dan dicatat jumlahnya di log JSON.

## 4. Pemetaan Wajib Kurikulum RPS & Referensi Acuan

### 4.1 Kepatuhan RPS Pemrosesan Teks (Minggu 1–16 & Materi Tambahan)

* **Minggu 1 (Linguistics):** Level fonetik (`gacir`/`gachor`/`jepey`), morfologi (`MantappPulau777`), semantik, dan *Wittgenstein's Language Games* (*Semantic Hijacking*).
* **Minggu 2 (String, Regex & Visualisasi):** *Code point* Unicode, `re.sub`/`re.findall`, grafik distribusi obfuskasi, *Word Cloud*.
* **Minggu 3 (Web Scraping):** Selesai via `src/01_scrape_youtube_raw.py` (`youtube-comment-downloader` + `yt-dlp` fallback, log metadata video & *checkpoint*).
* **Minggu 4 (Text Preprocessing):** Komparasi *Raw/Minimal* vs *4-Layer Morphology-Unicode Normalization*, *chat words*, dan evaluasi selektif *stopwords/stemming* Sastrawi.
* **Minggu 5 (TF-IDF):** Penanganan *sparsity* & OOV melalui `TfidfVectorizer` gabungan Word (1–2 gram) + Character (`char_wb` 3–5 gram) dengan `smooth_idf=True`.
* **Minggu 6 (Word Embeddings — FastText):** Representasi *dense vector* $X \in \mathbb{R}^{T \times d}$ menggunakan **Custom FastText** (*sub-word* 3–5 gram) yang dilatih dari nol pada seluruh korpus raw; mengantisipasi kelemahan kemiripan leksikal (`sport77` vs `pulau777`) dengan lapisan konteks Bi-LSTM di atasnya.
* **Minggu 7 (Text Similarity):** *Levenshtein Distance* untuk menangkap kandidat plesetan saat *sampling*, dan *Cosine Similarity* vektor FastText untuk mengukur kedekatan *Semantic Hijacking* (*Top-5 Nearest Neighbors*).
* **Minggu 8–10 (Clustering & Topic Modeling):** **LDA** (evaluasi *Coherence Score* $C_v$ + `pyLDAvis`) dan **Clustering** (*K-Means*, *Agglomerative Ward*, *DBSCAN* dengan *Silhouette Score* & *Davies-Bouldin Index*) khusus pada himpunan komentar positif Judol.
* **Minggu 11 (Text Summarization):** Secara rasional **tidak dipaksakan** karena teks komentar pendek (median 8 kata); agregasi wawasan dijawab oleh LDA & Clustering.
* **Materi Tambahan (NN, Validasi, Evaluasi & Produksi):** MLP & Bi-LSTM dilatih *from scratch*, Fine-Tuned IndoBERT, *StratifiedGroupKFold* 5-Fold CV, *Hyperparameter Tuning*, *Class Weighting*, *Confusion Matrix*, **MCC**, F1-Score, PR-AUC, *Error Analysis* (FP/FN), dan *Deployment Profiling* (Latensi, Throughput, CPU, DRAM, VRAM).

### 4.2 Referensi Inti Acuan Metodologi

1. **Prakoso et al. (2025, IEEE ICAITech):** Obfuskasi simbol/spasi/Unicode di YouTube; IndoBERT Base unggul ($F_1 = 0.9904$).
2. **Anderson et al. (2026, IEEE ISIBER):** Preprocessing font konsisten menaikkan performa Transformer (IndoBERT $F_1 = 0.9850$); dasar perluasan ke 4 lapis lintas 3 model.
3. **Ammar et al. (2025, JAIC):** Model dua arah (Bi-LSTM/Bi-GRU) + *class weighting* unggul menangani data *imbalanced* komentar judol YouTube; menyarankan riset lanjutan pada Transformer & lintas platform.
4. **Santosa et al. (2025, IEEE ICoABCD):** Pelabelan *Human-in-the-Loop* berbantuan LLM + perbandingan model klasik vs Transformer; menyarankan pengujian lintas platform (TikTok/Reels).
5. **Bitton et al. (2022, NAACL) & Boucher et al. (2022, IEEE S&P):** Landasan *Adversarial Text Normalization* dan serangan *imperceptible characters* (`U+200B`, homoglyph).
6. **Koto et al. (2021, EMNLP) & Glenn et al. (2023, NCA):** Landasan adaptasi bahasa informal media sosial Indonesia pada BERT dan Bi-LSTM.
7. **Sentana et al. (2026, IEEE ICOSAAS):** Catatan metodologis risiko *data leakage* akibat replikasi teks bot saat validasi silang $\rightarrow$ alasan penggunaan `StratifiedGroupKFold`.

## 5. Spesifikasi Teknis Pipa Kerja End-to-End (Modul per Modul)

### Tahap 1 — Akuisisi Data Raw (`src/01_scrape_youtube_raw.py`) — [SELESAI]

* Jangan ubah data hasil *scraping* di `data/raw/`.

### Tahap 2 — Modul Normalisasi Morfologi-Unicode 4 Lapis (`src/02_normalization_pipeline.py`)

Bangun modul Python *reusable* dan *stateless* (dapat dipanggil baik saat *batch preprocessing*, di dalam Master Notebook, maupun saat *real-time inference* produksi) dengan dua mode jalur input:

1. **Jalur A — `normalize_raw_minimal(text: str)` (Baseline):**
   * Hanya membuang karakter kontrol/baris kosong teknis dan merapikan spasi berlebih (`re.sub(r"\s+", " ", text).strip()`).
   * **DILARANG** menghapus atau mengubah huruf Unicode styling, homoglyph, combining marks, CamelCase, maupun leetspeak agar skenario *Raw* benar-benar menguji ketahanan model mentah.
2. **Jalur B — `normalize_4layer(text: str, profile: str = "neural")` (Proposed):**
   Terapkan secara ketat berurutan 4 lapis berikut, sekaligus kembalikan kamus *meta-features* (jumlah karakter Unicode styling, homoglyph, combining marks, space-split, camelcase, leetspeak, serta bendera biner obfuskasi):
   * **Lapis 1 (Zero-Width, Combining Marks & Unicode NFKD):**
     * Hapus karakter tak kasatmata (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u2060`, `\u00ad`) agar prefix `@username` balasan YouTube tidak salah terhitung sebagai obfuskasi.
     * Petakan *Regional Indicator runs* ($\ge 3$ huruf), *Squared/Circled/Negative Enclosed Alphanumerics* (`🄿🅄🄻🄰🅄`, `🅟🅤🅛🅐🅤`), *Small Caps*, *Circled Digits*, dan *Letterlike Symbols* ke ASCII dasar.
     * Jalankan `unicodedata.normalize("NFKD", text)` lalu buang seluruh karakter kategori Unicode `Mn` (*Nonspacing Combining Marks*, termasuk `U+035F` pada `P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟`).
   * **Lapis 2 (Cross-Alphabet Homoglyph Mapping):**
     * Terapkan kamus pemetaan eksplisit karakter Sirilik (`Я/я->r`, `О/о->o`, `А/а->a`, `Е/е->e`, `Р/р->p`, `С/с->c`, `Т/т->t`, `Х/х->x`, `К/к->k`, `М/м->m`, `Н/н->h`, `В/в->b`, `У/у->y`, `Ѕ/ѕ->s`, `І/і->i`) dan Yunani (`ρ->p`, `υ->u`, `τ->t`, `α->a`, `ε->e`, `ο->o`, `κ->k`, `χ->x`, `ω->w`, `σ/ς->s`, `ι->i`, `ℓ->l`) ke ASCII Latin standar.
   * **Lapis 3 (Morphological Space-Merge, Separator, CamelCase Split & Context-Aware Leetspeak):**
     * **Separator Collapse:** Satukan huruf yang dipisah tanda `/._|` berurutan (`P/U/L/A/U/W/I/N` $\rightarrow$ `PULAUWIN`).
     * **Space-Merge:** Gabungkan potongan huruf 1–2 karakter yang terpisah spasi (`de po` $\rightarrow$ `depo`, `P UL 4 U W 1 N` $\rightarrow$ `PUL4UW1N`, `PU LA U 7 7 7` $\rightarrow$ `pulau777`) tanpa menggabungkan *stopword* 2 huruf biasa (`di`, `ke`, `yg`, `ga`, `gk`).
     * **CamelCase & Prefix Split:** Pisahkan transisi `aA` (`diPulau777` $\rightarrow$ `di pulau777`, `MantappPulau777` $\rightarrow$ `mantapp pulau777`, `GAmpangMenang` $\rightarrow$ `gampang menang`) serta prefiks menempel (`dipulauwin` $\rightarrow$ `di pulauwin`).
     * **Context-Aware Leetspeak:** Hanya ubah angka leetspeak (`0->o, 4->a, 3->e, 1->i, 5->s, 7->t`) jika diapit huruf alfabet di kiri dan kanan (`PUL4UW1N` $\rightarrow$ `pulauwin`, `g4c0r` $\rightarrow$ `gacor`). **WAJIB LINDUNGI:** sufiks angka situs (`777`, `888`, `999`, `77`, `88`, `99`, `4d`, `46`, `138`, `303`, `168`, `855`), skor pertandingan (`2-1`), tahun (`2025`/`2026`), dan *whitelist* entitas sah (`sport77`, `liga1`, `ps5`, `cr7`, `u23`).
   * **Lapis 4 (Standardisasi Fonetik, Elongasi, Casefolding & Kebijakan Stopword/Stemming):**
     * Normalisasi mention `@username` $\rightarrow$ `<user>` (atau hapus pada mode TF-IDF/LDA) dan URL $\rightarrow$ `<url>`.
     * Reduksi pengulangan huruf $\ge 3$ kali (`trossss` $\rightarrow$ `tros`, `gedeee` $\rightarrow$ `gede`).
     * Konversi kamus slang/fonetik domain terukur (`gacir/gachor` $\rightarrow$ `gacor`, `jepe/jepey` $\rightarrow$ `jp`, `wede` $\rightarrow$ `wd`, `mekswin` $\rightarrow$ `maxwin`, `jakpot` $\rightarrow$ `jackpot`, `dftr` $\rightarrow$ `daftar`, `gk/gak/ga` $\rightarrow$ `tidak` sesuai profil).
     * *Casefolding* (`lower()`), pembersihan tanda baca sisa dengan tetap menjaga token alfanumerik situs (`pulau777`, `mona4d`).
     * **Kebijakan Profil Stopwords & Stemming Sastrawi (KRITIS):**
       * `profile="lexical"` (untuk **TF-IDF** & **LDA**): Boleh menerapkan *stopword removal* selektif + *stemming* Sastrawi (tetap mempertahankan kata negasi kritis: `stop`, `berhenti`, `jangan`, `bukan`, `anti`, `blokir`, `korban`, `bot`).
       * `profile="neural"` (untuk **FastText-BiLSTM** & **IndoBERT**): **NON-AGRESIF** — jangan hapus kata tugas/negasi (`di`, `tidak`, `gak`, `jangan`, `stop`, `bukan`) dan jangan lakukan *stemming* Sastrawi agar konteks sintaksis dan struktur negasi anti-judol tetap utuh.

* **Unit Test Wajib (`tests/test_normalization_pipeline.py`):** Minimal 40+ kasus uji *pytest* mencakup seluruh 7 jenis obfuskasi, *edge cases* angka (`sport77`, `2-1`, `pulau777`), *hard negatives* (`gacor` bola, anti-judol), ZWSP, dan verifikasi *idempotency*.

### Tahap 3 — Sampling Berstrata, Pre-Labeling LLM & Audit Label Studio (`src/03_prelabeling_llm.py` & `src/03b_merge_labelstudio_and_kappa.py`)

1. **Pembentukan Working Dataset (Target: 5.000 Komentar):**
   Dari korpus mentah aktif (setelah *drop* baris kosong), bentuk sampel berstrata berjumlah **5.000 baris** (`seed = 42`) dengan komposisi seimbang dan menantang:
   * **Bucket A ($\approx 1.650$ baris):** Seluruh kandidat positif dari monitor internal (`analyze_comment_in_memory`) + kandidat tambahan berjarak *Levenshtein* $\le 1$ terhadap daftar situs/frasa inti (untuk menangkap variasi plesetan baru yang lolos Regex).
   * **Bucket B ($\approx 1.000$ baris — *Hard Negatives*):** Komentar yang tidak terdeteksi sebagai situs judol, namun memuat kata pemicu kontekstual (`gacor`, `menang`, `max`, `deposit`, `wd`, `dewa`, `pulau`, `berkah`, `sport77`, `hoki`, `cuan`, `judol`, `bot`) atau memakai *Unicode styling* / *homoglyph* non-judol.
   * **Bucket C ($\approx 2.350$ baris — *Stratified Random Negatives*):** Sampel acak proporsional lintas 5 domain (`Gaming Esports`, `Sepak Bola & Podcast`, `Kuliner & Hiburan`, `Politik & Debat`, `Umum/Snowball`).
   * *Catatan:* Tetap pertahankan kolom `raw_text` asli (tanpa *autocorrection*) dan sertakan kolom `normalized_preview` hanya sebagai bantuan baca anotator.
2. **Pre-Labeling LLM Zero-Shot (`src/03_prelabeling_llm.py`):**
   * Gunakan API LLM lokal/cloud (fleksibel via variabel lingkungan: OpenAI-compatible / Ollama Mistral/Qwen / Gemini API) dengan *temperature* `0.0` dan output JSON terstruktur: `{"label": 0|1, "confidence": 0.0-1.0, "reason": "..."}`.
   * **Rubrik Label Ketat dalam System Prompt:**
     * `1 (Promosi Judol)`: Mempromosikan/mengajak/menyebut nama situs judi/slot/togel, testimoni palsu menang/WD/JP, atau komentar pujian palsu yang menyisipkan merek situs terobfuskasi.
     * `0 (Non-Judol)`: Komentar normal, slang sepak bola/gaming sah (`"timnas gacor"`, `"menang 2-0"`), entitas sah (`"Sport77"`, `"Dewa United"`), **komentar mengkritik/edukasi anti-judol** (`"stop deposit"`, `"banyak bot judol"`), maupun pengguna biasa dengan *font* gaya.
   * Ekspor hasil ke format **Label Studio JSON** (`data/interim/labelstudio_import.json`) dengan *pre-annotation* (`predictions`) terisi otomatis dan penanda prioritas audit (`priority_audit = True` untuk semua prediksi `1`, semua Bucket B *hard negatives*, dan semua kasus `confidence < 0.85`).
3. **Audit Manual & Cohen's Kappa (`src/03b_merge_labelstudio_and_kappa.py`):**
   * Ekspor pula paket `data/interim/iaa_overlap_300.json` berisi **300 sampel berstrata** (100 kandidat positif, 100 *hard negatives*, 100 normal) untuk dilabeli secara independen oleh minimal 2 anggota tim.
   * Skrip penggabung menghitung **Cohen's Kappa** ($\kappa$, target $\kappa \ge 0.85$), mencatat tabel *disagreement resolution*, lalu menghasilkan **Gold Standard Dataset** terkunci di `data/processed/gold_standard_labeled.csv`.

### Tahap 4 — Pembagian Fold Anti-Leakage & EDA Dua Tahap (`src/04_splits_and_eda.py`)

1. **Kunci Pembagian Data Anti-Leakage (`data/processed/cv_splits_seed42.csv`):**
   * Buat kolom `text_group_id` berbasis *hash* teks ternormalisasi (atau *near-duplicate cluster*) sehingga seluruh komentar botnet yang identik/kembar **selalu jatuh pada *fold* yang sama**.
   * Terapkan **`StratifiedGroupKFold(n_splits=5)`** dengan pengacakan deterministik (`seed = 42`) untuk seluruh evaluasi ablasi $2 \times 3$.
   * Simpan nomor *fold* (`fold` 0–4) ke `data/processed/cv_splits_seed42.csv` agar **seluruh 6 skenario model menggunakan *split* yang 100% identik**.
2. **EDA Tahap 1 (Pasca Pre-Processing):**
   * Hitung & plot: penurunan ukuran kosakata (*Vocabulary Shrinkage* %), penurunan rasio OOV antar-*fold* sebelum vs sesudah normalisasi 4 lapis, frekuensi 7 jenis obfuskasi lintas 5 domain, distribusi panjang karakter/kata (Judol vs Non-Judol), dan *Word Cloud* komparatif.
3. **EDA Tahap 2 (Pasca Feature Engineering):**
   * Latih *Custom FastText* pada seluruh korpus mentah ternormalisasi, lalu buat proyeksi **t-SNE / UMAP 2D** untuk memvisualisasikan *Semantic Hijacking* (pergeseran kata `"pulau"`, `"gacor"`, `"berkah"`, `"menang"` mendekati `"jp"`, `"wd"`, `"pulauwin"`, `"mona4d"`).
   * Ekspor tabel **Cosine Similarity Top-5 Nearest Neighbors** untuk kata target (`pulau777`, `pulauwin`, `gacor`, `sport77`, `deposit`) dan perbandingan matriks *sparsity* (%) TF-IDF sebelum vs sesudah normalisasi.
   * Seluruh grafik disimpan beresolusi **300 DPI** di `outputs/figures/`.

### Tahap 5 — Matriks Eksperimen Ablasi $2 \times 3$ (Skrip 05, 06, 07)

Setiap skrip model wajib dijalankan pada **kedua skenario input**:
* `--variant raw` (Jalur A: Teks Mentah Minimal)
* `--variant normalized` (Jalur B: Pipa Normalisasi 4 Lapis)

Dan **WAJIB** menyimpan: (a) prediksi *out-of-fold* (OOF) probabilitas & kelas biner di `outputs/metrics/oof_{model}_{variant}.csv`, (b) ringkasan metrik per *fold* + $\text{Mean} \pm \text{SD}$ (MCC, Positive F1, Macro F1, Precision, Recall, PR-AUC, ROC-AUC, Confusion Matrix) di `outputs/metrics/eval_{model}_{variant}.json`, dan (c) bobot model terbaik di `outputs/models/`.

#### Generasi 1: TF-IDF N-Gram + Linear SVM & MLP (`src/05_train_tfidf_models.py`)

* **Feature Union:** Gabungan `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), smooth_idf=True, sublinear_tf=True, max_features=12500)` + `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), smooth_idf=True, sublinear_tf=True, max_features=12500)` (total maks 25.000 fitur). **WAJIB di-fit hanya pada *train fold*** (nol kebocoran IDF).
* **Model 1A (Linear SVM):** `LinearSVC(class_weight="balanced", random_state=42)` + `CalibratedClassifierCV` untuk skor probabilitas PR-AUC; tuning parameter $C \in \{0.1, 0.5, 1.0, 2.0\}$.
* **Model 1B (MLP *from scratch*):** Arsitektur PyTorch / scikit-learn 2 lapis tersembunyi (ReLU + Dropout 0.3 + `BCEWithLogitsLoss(pos_weight)`), AdamW, *early stopping* berbasis *Validation MCC*.

#### Generasi 2: Custom FastText + Bi-LSTM *from Scratch* (`src/06_train_fasttext_bilstm.py`)

* **Unsupervised Custom FastText (`gensim.models.FastText`):**
  * Dilatih dari nol pada **seluruh korpus raw aktif** (49.437 atau 81.066 komentar — *unsupervised*, tanpa label) dengan `sg=1` (Skip-gram), `min_n=3`, `max_n=5`, `vector_size` (tuning 100 vs 200), `window=5`, `epochs=10`, `seed=42`.
  * Buat dua model FastText terpisah: satu dilatih di teks `raw`, satu dilatih di teks `normalized` agar uji ablasi 100% adil.
* **Arsitektur Bi-LSTM (PyTorch *from scratch*):**
  * `nn.Embedding.from_pretrained(fasttext_matrix, freeze=False)` $\rightarrow$ `SpatialDropout1D` $\rightarrow$ `nn.LSTM(bidirectional=True, batch_first=True)` $\rightarrow$ gabungan *Global Max Pooling* + *Global Average Pooling* $\rightarrow$ `Linear + ReLU + Dropout` $\rightarrow$ `Linear(1)`.
  * `max_len = 96` (mencakup $>95\%$ korpus karena P95 = 34 kata).
  * Penanganan *imbalance*: `nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)`.
  * *Hyperparameter Tuning* terstruktur (Grid/Optuna pada fold validasi): `num_layers` $\in \{1, 2\}$, `hidden_size` $\in \{64, 128\}$, `dropout` $\in \{0.2, 0.3, 0.5\}$, `lr` $\in \{10^{-3}, 5 \times 10^{-4}\}$, `batch_size` $\in \{32, 64\}$, *gradient clipping* `1.0`, *early stopping* berbasis *Validation MCC*.

#### Generasi 3: Fine-Tuned IndoBERT (`src/07_train_indobert.py`)

* **Model Dasar:** `indobenchmark/indobert-base-p1` (Hugging Face `transformers`).
* **Konfigurasi Fine-Tuning:**
  * `max_length = 128`, token klasifikasi `[CLS]`.
  * Optimizer `AdamW`, *linear warmup* 10%, `weight_decay = 0.01`, `epochs = 4`, tuning `lr` $\in \{2 \times 10^{-5}, 3 \times 10^{-5}\}$ dan `batch_size` $\in \{16, 32\}$.
  * Penanganan *imbalance*: *Weighted Cross-Entropy* (bobot invers frekuensi kelas) atau *Focal Loss* ($\gamma = 2.0$), serta *early stopping* / *checkpoint selection* berbasis **Validation MCC**.
  * Catat pula rasio token `[UNK]` (*Unknown Token Rate*) pada skenario `raw` vs `normalized` sebagai bukti mekanistik mengapa IndoBERT membutuhkan normalisasi 4 lapis.

### Tahap 6 — Analisis Hilir: LDA, Clustering & Error Analysis (`src/08_lda_clustering_error.py`)

1. **Topic Modeling (LDA — Khusus Subset Positif Judol Tervalidasi):**
   * Gunakan `gensim.models.LdaMulticore` pada teks hasil normalisasi profil `lexical`.
   * Sapu jumlah topik $K \in \{2, 3, 4, 5, 6, 7, 8\}$ dan pilih $K$ optimal berdasarkan **Coherence Score ($C_v$)**.
   * Simpan grafik kurva $C_v$, tabel *Top-10 Keywords* per topik, interpretasi modus bot, dan visualisasi interaktif `outputs/figures/lda_pyldavis.html`.
2. **Text Clustering (Khusus Subset Positif Judol):**
   * Ubah dokumen positif menjadi vektor (TF-IDF + TruncatedSVD 50D dan rata-rata vektor Custom FastText).
   * Bandingkan 3 keluarga algoritma sesuai RPS Minggu 9: **K-Means**, **Agglomerative Clustering (Ward + Dendrogram)**, dan **DBSCAN** (deteksi kampanye *template botnet* padat vs *noise*).
   * Evaluasi dengan **Silhouette Score** dan **Davies-Bouldin Index**; visualisasikan klaster dengan UMAP/t-SNE.
3. **Error Analysis Sistematis:**
   * Bandingkan prediksi OOF seluruh 6 skenario ablasi; ekspor tabel kategori galat **False Positive (FP)** (misal: slang bola, anti-judol, entitas sah) dan **False Negative (FN)** (misal: obfuskasi baru, kalimat terlalu pendek) ke `outputs/metrics/error_analysis_report.csv` beserta contoh komentar verbatimnya.

### Tahap 7 — Uji Lintas Platform, Deployment Profiling & Prototipe (`src/09_benchmark_and_external.py` & `app/demo_moderator.py`)

1. **External Cross-Platform Test Set (`data/processed/external_test_set.csv`):**
   * Evaluasi model terbaik dari tiap generasi (tanpa *re-training*) pada **200–300 komentar eksternal** yang dikumpulkan & dilabeli dari platform non-YouTube (**TikTok / X**) untuk mengukur ketahanan *out-of-domain* (menjawab celah riset *Ammar et al., 2025* & *Santosa et al., 2025*).
2. **Benchmark Metrik Produksi (*Deployment Profiling*):**
   * **WAJIB dijalankan di proses Python terpisah per model** (`--model tfidf`, `--model bilstm`, `--model indobert`) agar pengukuran memori RAM/VRAM bersih dari residu model lain.
   * Aktifkan `model.eval()` + `torch.inference_mode()`, lakukan `warmup = 20` sebelum pencatatan waktu, dan wajib panggil `torch.cuda.synchronize()` sebelum & sesudah inferensi GPU.
   * Uji dua skenario: `batch_size = 1` (simulasi REST API *real-time* $\rightarrow$ ukur **Latency Mean, P50, P95 ms/komentar**) dan `batch_size = 32` (simulasi moderasi massal $\rightarrow$ ukur **Throughput komentar/detik**).
   * Catat: **CPU Utilization (%)** via `psutil.Process().cpu_times()`, **Peak CPU RAM/DRAM (MB)** via background sampler `memory_info().rss`, **Peak GPU VRAM (MB)** via `torch.cuda.max_memory_allocated()`, **Ukuran Artefak Disk (MB)**, serta **Latensi End-to-End** (waktu Normalisasi 4 Lapis + waktu Inferensi Model).
   * Rekam spesifikasi perangkat uji (CPU, RAM, GPU, OS, versi Python/PyTorch) ke `outputs/metrics/deployment_benchmark.json`.
3. **Prototipe Lokal Moderasi (`app/demo_moderator.py`):**
   * Aplikasi web lokal ringan (FastAPI atau Streamlit) yang menerima input teks komentar, menampilkan hasil transformasi Normalisasi 4 Lapis secara *real-time*, skor probabilitas Judol, waktu inferensi (ms), dan status keputusan (*"Terdeteksi Judol — Rekomendasi Moderasi"* vs *"Komentar Aman"*).

### Tahap 8 — Master Notebook Reproducible (`notebooks/Main_Pipeline_Pemteks_Judol.ipynb`) — [ETALASE UTAMA DOSEN]

Sesuai preferensi pola **Hybrid (1 Master Notebook)** untuk tautan kode Lampiran Laporan Akhir, bangun **satu Master Notebook terpadu** (`notebooks/Main_Pipeline_Pemteks_Judol.ipynb`) yang bersih, naratif, dan memanggil fungsi modular dari `src/`. Pemisahan antar-tahap dilakukan secara tegas menggunakan ***cell* Markdown ber-heading & daftar isi internal**:

* **Bagian 0 — Setup Environment, Reproducibility & Kompatibilitas Colab:** Judul proyek, identitas tim, daftar isi anchor Markdown, auto-deteksi lingkungan lokal vs Google Colab (clone/mount repo + `sys.path.append`), instalasi dependensi opsional, penguncian `SEED = 42`, dan konfigurasi flag `RUN_FULL_TRAINING = False` (agar dosen/penilai bisa memverifikasi cepat dari artefak `outputs/metrics/` atau mengubah ke `True` untuk melatih ulang seluruh pipeline dari nol).
* **Bagian 1 — Audit Dataset Raw (*Immutable Corpus*):** Memuat `data/raw/raw_youtube_comments_v2_extra.csv` (atau gabungan), menampilkan statistik integritas, distribusi domain, panjang teks, dan 5–10 sampel verbatim obfuskasi vs *hard negatives*.
* **Bagian 2 — Demo Pipa Normalisasi Morfologi-Unicode 4 Lapis (`src/02_normalization_pipeline.py`):** Menjalankan transformasi langkah demi langkah (Lapis 1 $\rightarrow$ 4) pada sampel verbatim asli, menampilkan tabel perbandingan *Raw* vs *Normalized*, serta memverifikasi hasil `pytest tests/test_normalization_pipeline.py`.
* **Bagian 3 — Sampling 5.000 Data, Pre-Labeling LLM & Audit Label Studio:** Menampilkan ringkasan distribusi Bucket A/B/C, statistik *pre-labeling*, skor reliabilitas **Cohen's Kappa ($\kappa$)**, dan komposisi final `gold_standard_labeled.csv`.
* **Bagian 4 — Pembagian `StratifiedGroupKFold` & EDA Tahap 1 (Pasca Pre-Processing):** Verifikasi nol kebocoran grup antar-*fold*, grafik *Vocabulary & OOV Shrinkage*, peta 7 obfuskasi lintas 5 domain, dan *Word Cloud*.
* **Bagian 5 — Feature Engineering & EDA Tahap 2 (Pasca Feature Engineering):** Ringkasan matriks TF-IDF (*sparsity* sebelum vs sesudah), tabel *Cosine Similarity Top-5 Nearest Neighbors*, serta visualisasi **t-SNE / UMAP *Semantic Hijacking*** dari *Custom FastText*.
* **Bagian 6 — Eksperimen Matriks Ablasi $2 \times 3$ (TF-IDF vs FastText-BiLSTM vs IndoBERT):** Mengimpor dan menjalankan/menampilkan hasil 6 skenario (*Raw* vs *Normalized* lintas 3 generasi), tabel perbandingan terpadu ($\text{Mean} \pm \text{SD}$ MCC, F1, Precision, Recall, PR-AUC), grafik kenaikan $\Delta\text{MCC}$ & $\Delta F_1$, kurva PR, serta rasio `[UNK]` IndoBERT.
* **Bagian 7 — Error Analysis & Uji Generalisasi Lintas Platform (*External Test Set*):** Bedah tabel contoh nyata FP dan FN per generasi model, serta tabel skor model terbaik pada 200–300 komentar eksternal X/TikTok.
* **Bagian 8 — Analisis Hilir Unsupervised (LDA & Text Clustering Subset Positif):** Kurva *Coherence Score* ($C_v$), tabel topik & interpretasi modus bot LDA, perbandingan *Silhouette Score* & *Davies-Bouldin Index* (K-Means vs Agglomerative vs DBSCAN), serta plot klaster.
* **Bagian 9 — Deployment Profiling (Latensi, Throughput, CPU, DRAM, VRAM) & Kesimpulan Model Terbaik:** Memanggil `src/09_benchmark_and_external.py` melalui **`subprocess.run()` terpisah per model** (WAJIB agar memori kernel Jupyter tidak mencemari pengukuran RAM/VRAM!), menampilkan tabel *trade-off* akurasi vs biaya komputasi, serta demo fungsi prediksi langsung pada 5 komentar uji baru.

## 6. Struktur Direktori Standar Proyek

```text
Pemteks_UAS Project/
├── README.md                                       # Ringkasan repo + tombol "Open in Colab"
├── konteks_projek.md
├── requirements.txt
├── notebooks/
│   └── Main_Pipeline_Pemteks_Judol.ipynb           # [UTAMA] 1 Master Notebook (terpisah via cell MD)
├── data/
│   ├── raw/                                        # 100% IMMUTABLE / READ-ONLY
│   │   ├── raw_youtube_comments.csv                # Gelombang 1: 31.629 komen, 106 video
│   │   ├── source_videos_log.csv
│   │   ├── raw_youtube_comments_v2_extra.csv       # Gelombang 2 (Primary): 49.437 komen, 93 video
│   │   ├── source_videos_log_v2_extra.csv
│   │   └── scraping_checkpoint.json
│   ├── interim/
│   │   ├── working_5000_sampled.csv                # 5.000 kandidat (A + Hard Neg + Normal)
│   │   ├── prelabeled_llm.csv                      # Output LLM Zero-Shot + confidence
│   │   ├── labelstudio_import.json                 # Siap impor Label Studio
│   │   ├── iaa_overlap_300.json                    # Paket uji Cohen's Kappa
│   │   └── dataset_normalized_4layer.csv           # Hasil Normalisasi 4 Lapis + meta-features
│   └── processed/
│       ├── gold_standard_labeled.csv               # Final hasil audit Label Studio
│       ├── cv_splits_seed42.csv                    # Kunci StratifiedGroupKFold 5-Fold
│       └── external_test_set.csv                   # 200-300 komentar uji X/TikTok
├── src/
│   ├── 01_scrape_youtube_raw.py                    # [SELESAI]
│   ├── 02_normalization_pipeline.py                # Pipa 4 Lapis + meta-features
│   ├── 03_prelabeling_llm.py                       # Sampling 5k + LLM Zero-Shot + export LS
│   ├── 03b_merge_labelstudio_and_kappa.py          # Gabung hasil LS + hitung Cohen's Kappa
│   ├── 04_splits_and_eda.py                        # StratifiedGroupKFold + EDA Tahap 1 & 2
│   ├── 05_train_tfidf_models.py                    # Gen 1: TF-IDF Word/Char + SVM & MLP
│   ├── 06_train_fasttext_bilstm.py                 # Gen 2: Custom FastText + Bi-LSTM
│   ├── 07_train_indobert.py                        # Gen 3: Fine-Tuned IndoBERT + UNK rate
│   ├── 08_lda_clustering_error.py                  # LDA, Clustering & Error Analysis
│   └── 09_benchmark_and_external.py                # Deployment Profiling & External Test
├── tests/
│   ├── test_scraper_monitor.py                     # [SELESAI - 60/60 lulus]
│   └── test_normalization_pipeline.py              # Unit test pipa 4 lapis
├── app/
│   └── demo_moderator.py                           # Prototipe detektor lokal
├── outputs/
│   ├── figures/                                    # Grafik 300 DPI + pyLDAvis HTML
│   ├── metrics/                                    # JSON/CSV hasil CV, Ablasi, Kappa, Benchmark
│   └── models/                                     # Bobot & tokenizer tersimpan
└── docs/                                           # Proposal & Laporan Akhir (maks 15 hal)
```

## 7. Aturan Ketat Operasional (Guardrails untuk AI Agent Antigravity)

1. **Zero Fabrication Policy:** Dilarang keras mengarang, memalsukan, atau memperkirakan skor metrik (MCC, F1, Kappa, latensi, VRAM, maupun contoh komentar). Seluruh angka dan tabel wajib dihasilkan langsung dari eksekusi skrip pada data nyata.
2. **Immutability of Raw Data:** Jangan pernah memodifikasi, menimpa, atau menghapus berkas di `data/raw/`.
3. **Strict Anti-Leakage Discipline:**
   * Wajib gunakan `StratifiedGroupKFold` berbasis teks ternormalisasi agar duplikat botnet tidak terpisah ke *train* dan *validation*.
   * Seluruh transformator terawasi (`TfidfVectorizer`, *threshold tuning*, *class weight*) wajib di-`fit()` **hanya** di dalam *training fold*.
   * *Custom FastText* hanya dilatih secara *unsupervised* (tanpa informasi label).
4. **Deterministic Reproducibility:** Kunci `SEED = 42` pada `random`, `numpy`, `torch`, `torch.cuda`, dan `scikit-learn` di setiap skrip maupun di dalam Master Notebook.
5. **Hybrid Architecture & Clean Master Notebook Rule:**
   * Jangan menumpuk ribuan baris fungsi *parsing*/training mentah di dalam `.ipynb`; simpan implementasi inti di `src/*.py` dan impor ke `notebooks/Main_Pipeline_Pemteks_Judol.ipynb`.
   * Pisahkan setiap tahap eksperimen di Master Notebook menggunakan *cell* Markdown terstruktur (Bagian 0 s.d. Bagian 9) lengkap dengan narasi interpretasi singkat di bawah setiap grafik/tabel.
   * Eksekusi `src/09_benchmark_and_external.py` dari dalam notebook **wajib lewat `subprocess` terpisah per model** agar pengukuran DRAM/VRAM akurat dan tidak tercampur sisa memori kernel Jupyter.
   * Sebelum dikumpulkan, Master Notebook wajib dijalankan bersih secara berurutan (*Restart & Run All*) dan disimpan bersama seluruh *output* tabel & grafiknya (100% sinkron dengan angka di Laporan Akhir).
6. **Tech Stack Constraint:** Gunakan ekosistem Python standar (`pandas`, `numpy`, `scipy`, `scikit-learn`, `gensim`, `torch`, `transformers`, `Sastrawi`, `matplotlib`, `seaborn`, `umap-learn`, `pyLDAvis`, `psutil`, `pytest`, `jupyter`/`nbformat`, `fastapi`/`streamlit`). Jangan gunakan DuckDB.
7. **Test-Driven Verification:** Setiap kali membuat modul inti baru (`02_normalization_pipeline.py`, *split generator*, *evaluator*), buat dan jalankan *unit test* via `pytest` hingga 100% lulus sebelum melangkah ke tahap berikutnya.
8. **Kepatuhan Format Laporan Akhir (Minggu ke-16):** Semua grafik dan tabel yang diekspor ke `outputs/` harus rapi, berbahasa Indonesia baku (istilah asing dicetak miring pada narasi laporan), beresolusi 300 DPI, dan mendukung penyusunan Laporan Akhir (maksimal 15 halaman, font Open Sans 11 pt, spasi 1,0, sitasi APA 7th edition $\ge 10$ publikasi 5 tahun terakhir) serta tautan langsung ke `notebooks/Main_Pipeline_Pemteks_Judol.ipynb` pada bagian Lampiran.