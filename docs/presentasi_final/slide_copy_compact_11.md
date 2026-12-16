# Compact 11-Slide Canva Copy & Speaker Notes (`DAHd3xxlE0s`)

**Owner:** `@copy-architect`  
**Target Design:** `DAHd3xxlE0s` ("Presentasi Akhir Pemrosesan Teks — Normalisasi Komentar Judi Daring | Kelompok 9", 11 pages, `1920x1080` fixed)  
**Source Pages Copied from `DAHdgQBt-hk`:** `[1, 2, 5, 6, 8, 9, 13, 14, 15, 17, 19]`  
**Verified Metrics:** `outputs/metrics/*`, `data/processed/gold_standard_labeled.csv`, `data/processed/external_test_set.csv`, `src/02_normalization_pipeline.py`, `src/04_splits_and_eda.py`, `src/08_lda_clustering_error.py`, `src/09_benchmark_and_external.py`, `notebooks/Main_Pipeline_Pemteks_Judol.ipynb`, `app/demo_moderator.py`.

---

### Slide 1 (`PBy9tpz3hld8767L`) — Cover
- `PBy9tpz3hld8767L-LB4ZM9GtVVq7l4rZ` (`110, 95, 1600x36`, 30px bold):
  `PRESENTASI AKHIR • PEMROSESAN TEKS`
- Keep title (`Ketahanan Normalisasi pada Komentar Judi Daring`), subtitle (`TF-IDF–SVM / MLP  •  FastText–BiLSTM  •  IndoBERT`), summary (`Dari 81.066 komentar ke evaluasi 4 model pada 2 varian teks.`), 4 members + NIMs, `KELOMPOK 9  |  KELAS 2025B`, `DOSEN PENGAMPU: Dinda Galuh Guminta`, `S1 Sains Data • UNESA | Hasil tersedia s.d. 11 Desember 2026`.
- **Speaker Notes (Slide 1):**
  > Pembuka (±30 detik). Selamat pagi/siang Ibu Dinda dan rekan-rekan. Kami dari Kelompok 9 mempresentasikan hasil akhir proyek Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring. Presentasi ringkas 11 slide ini mencakup latar belakang, diagram alir penelitian, hasil preprocessing 4 lapis, hasil evaluasi model dan analisis modus bot/error, serta kesimpulan dan saran.

---

### Slide 2 (`PBKW7g1qW2M9QNXb`) — Latar Belakang Singkat & Tujuan Inti
- `PBKW7g1qW2M9QNXb-LBydkhMb9WZfHzN0` (`110, 95, 1710x74`, 60px bold):
  `LATAR BELAKANG & TUJUAN PENELITIAN`
- `PBKW7g1qW2M9QNXb-LBJ82vYsT4vHcdR9` (`110, 270, 930x48`, 38px bold):
  `01  MASALAH OBFUSKASI KARAKTER`
- `PBKW7g1qW2M9QNXb-LBTNlp8zzKClQD7m` (`110, 345, 960x115`, 32px):
  `Unicode bergaya, homoglif, spasi terpecah, dan leetspeak menyamarkan promosi (83,65% komentar judol terobfuskasi).`
- `PBKW7g1qW2M9QNXb-LB6mYf7CrhC7S4My` (`110, 520, 940x48`, 38px bold):
  `02  JEBAKAN KONTEKS & 3 FOKUS`
- `PBKW7g1qW2M9QNXb-LB7VgV4WDgx0jXtK` (`110, 595, 960x175`, 31px):
  `Slang olahraga (“gacor”, Sport77) dan kritik antijudi memicu false positive. Fokus uji: (1) dampak normalisasi, (2) model terkuat di YouTube vs X/TikTok, (3) modus bot & efisiensi.`
- Keep right comment screenshots (`PBKW7g1qW2M9QNXb-LBvk0TqfwRffYWRq`, `LB5bnjPNB8p3zY0L`, `LBGmZwfPpCcjC5dF`) + label `Contoh komentar yang ditemukan tim`.
- `PBKW7g1qW2M9QNXb-LBCzzBpL0xYmh3kN` (`110, 900, 1680x40`, 31px bold):
  `Cakupan: 81.066 komentar YouTube (5.000 gold) • 4 model × 2 varian input • 240 teks eksternal X & TikTok.`
- **Speaker Notes (Slide 2):**
  > Latar belakang (±45 detik). Promosi judi daring di kolom komentar YouTube semakin sulit dideteksi karena pelaku menyamarkan karakter—misalnya dengan font Unicode bergaya, homoglif Sirilik/Yunani, pemecahan spasi, dan leetspeak—hingga 83,65% komentar judol pada sampel gold mengandung obfuskasi. Sebaliknya, kata slang olahraga seperti gacor atau entitas Sport77 serta komentar kritik anti-judi sering memicu salah tandai. Oleh karena itu, kami menguji tiga pertanyaan utama: seberapa besar dampak normalisasi 4 lapis, model mana yang paling tangguh di dalam YouTube maupun di luar YouTube (240 teks X dan TikTok), serta bagaimana pola modus bot dan efisiensi inferensinya.

---

### Slide 3 (`PBzF5H8BccdPRY1z`) — Diagram Alir Penelitian (Draw.io)
- `PBzF5H8BccdPRY1z-LBqSpF2gHZfs3jF6` (`110, 80, 1700x76`, 62px bold):
  `DIAGRAM ALIR PENELITIAN`
- **Visual Slot (`110, 185, 1700x720`):** Replace the 6 old process boxes & 5 chevrons (`LBHnj5WCJ2cBrzHK` .. `LBpYq3JngMRDzyhb` and their text elements) with `flowchart-penelitian.drawio.png`.
- `PBzF5H8BccdPRY1z-LBNSDwLqrjP2tmxd` (`110, 935, 1700x36`, 29px bold):
  `Alur ujung-ke-ujung: akuisisi 81.066 komentar → audit 5.000 gold → ablasi Raw vs 4 Lapis → evaluasi & demo.`
- `PBzF5H8BccdPRY1z-LBjLggyB8W57jVCL` (`110, 1015, 1700x27`, 23px):
  `Sumber: src/01–09, app/demo_moderator.py, dan notebooks/Main_Pipeline_Pemteks_Judol.ipynb.`
- **Speaker Notes (Slide 3):**
  > Diagram alir ini merangkum seluruh pipeline penelitian dari awal hingga selesai. Dimulai dari akuisisi 81.066 komentar YouTube dua gelombang di lima domain, lalu sampling terarah 5.000 komentar dan pra-pelabelan LLM yang diaudit manual oleh tim di Label Studio hingga mencapai Cohen's Kappa 0,9308. Pada tahap percabangan preprocessing, data diproses melalui dua jalur paralel—jalur Raw Minimal sebagai baseline versus jalur Normalisasi Morfologi-Unicode 4 Lapis (profil lexical dan neural) disertai EDA tahap 1. Selanjutnya keempat model (TF-IDF–SVM, TF-IDF–MLP, FastText–BiLSTM, dan IndoBERT) dilatih menggunakan 5-fold StratifiedGroupKFold (4.675 grup unik, 0 bocor), lalu dievaluasi pada CV, uji eksternal 240 teks X/TikTok, analisis topik LDA & klasterisasi, analisis galat OOF, hingga benchmark dan demo moderasi Streamlit.

---

### Slide 4 (`PBZy9k1wc8kxrN6z`) — Dataset, Pelabelan & Pola Obfuskasi 5 Domain
- `PBZy9k1wc8kxrN6z-LB0DVL6WyhlwknNM` (`110, 90, 1700x79`, 60px bold):
  `DATASET, AUDIT LABEL & POLA OBFUSKASI`
- Top KPI Cards:
  - Card 1 `PBZy9k1wc8kxrN6z-LBtrSWlnwtRgsvvm` (`81.066`) + `PBZy9k1wc8kxrN6z-LBtr1k2VT1ws5Kkq` (`30px`):
    `KOMENTAR RAW\n31.629 v1 + 49.437 v2 • 5 domain`
  - Card 2 `PBZy9k1wc8kxrN6z-LBRXwv8DYqLfWQkk` (`5.000`) + `PBZy9k1wc8kxrN6z-LBQQQmK8GChBpBhx` (`30px`):
    `DATA GOLD\n2.016 v1 + 2.984 v2_extra`
  - Card 3 `PBZy9k1wc8kxrN6z-LBlm6GX1qm8GNKGG` (`0,9308`) + `PBZy9k1wc8kxrN6z-LBdPZF8Qrl5Hl73s` (`28px`):
    `COHEN’S KAPPA\n300 overlap • 10 konsensus • LLM 99,12%*`
- Bottom Left (`110, 560, 860x300`):
  - `PBZy9k1wc8kxrN6z-LBJGGswVr8bCQqN6` (`110, 565, 860x42`, 34px bold):
    `OBFUSKASI 5 DOMAIN (32,28% GOLD = 1.614/5.000)`
  - `PBZy9k1wc8kxrN6z-LBklmykmcQFZy2CF` (`110, 625, 860x220`, 27px):
    `Gaming Esports 46,52% (748/1.608) • Sepak Bola 35,03% (399/1.139)\nKuliner 30,19% (243/805) • Umum 20,67% (197/953) • Politik 5,45% (27/495)\nJenis terbanyak: unicode_styling (1.314), space_split (415), camelcase (153), leetspeak (123).`
- Bottom Right (`1040, 565, 760x280`):
  - Keep `LABEL SETELAH AUDIT`: `3.373 nonjudol (67,46%)`, `1.627 judol (32,54%)`, and the proportional bar!
- Bottom Takeaway & Notes:
  - `PBZy9k1wc8kxrN6z-LBzhfrzV0FTwtntW` (`110, 910, 1700x37`, 29px bold):
    `83,65% komentar judol (1.361/1.627) terobfuskasi vs hanya 7,50% pada nonjudol (253/3.373).`
  - `PBZy9k1wc8kxrN6z-LBR1CgJYh3cgMxJw` (`110, 965, 1700x32`, 24px):
    `*Sampling terarah (1.500 judol, 1.000 sulit, 2.500 reguler) bukan prevalensi YouTube; pra-label LLM di Label Studio berpotensi anchoring bias.`
  - `PBZy9k1wc8kxrN6z-LBjWYBFdHdTq2dXZ` (`110, 1020, 1700x26`, 22px):
    `Sumber: scraping_summary_v2.json; gold_standard_audit.json; gold_standard_labeled.csv; eda_obfuscation_by_domain.csv.`
- **Speaker Notes (Slide 4):**
  > Dari 81.066 komentar mentah, kami menyusun 5.000 sampel gold (2.016 V1 + 2.984 V2_extra) melalui sampling terarah: 1.500 kandidat judol, 1.000 kandidat sulit, dan 2.500 reguler berstrata, menghasilkan 3.373 nonjudol (67,46%) dan 1.627 judol (32,54%). Kesepakatan antarpenilai mencapai Kappa 0,9308 pada 300 overlap dengan 10 konsensus, sementara kecocokan LLM terhadap gold adalah 99,12% (4.956/5.000) dengan catatan tugas Label Studio menampilkan praprediksi LLM sehingga berpotensi memicu anchoring bias. Di seluruh 5 domain gold, tingkat obfuskasi tertinggi berada di Gaming Esports (46,52%) dan Sepak Bola & Podcast (35,03%), disusul Kuliner & Hiburan (30,19%), Umum/Snowball (20,67%), dan Politik & Debat Live (5,45%), dengan dominasi unicode_styling (1.314) dan space_split (415). Secara keseluruhan, 83,65% komentar judol memakai obfuskasi.

---

### Slide 5 (`PBl7g5jbZ2vsL9q8`) — Preprocessing: Normalisasi 4 Lapis & Mekanisme Pengaruh ke Model
- `PBl7g5jbZ2vsL9q8-LBYrrzjq1CfmYRhF`: `NORMALISASI MORFOLOGI–UNICODE 4 LAPIS`
- Cards 01–04:
  - `01 UNICODE` (`PBl7g5jbZ2vsL9q8-LB9826Qk03LBkl4h`, 28px): `Hapus zero-width, font bergaya, & combining marks.\n(Wajib L1 dulu → ASCII dasar)`
  - `02 HOMOGLIF` (`PBl7g5jbZ2vsL9q8-LBDclMznqWWwPlzm`, 28px): `Petakan Sirilik/Yunani ke Latin.\n(Wajib L2 sebelum pola ASCII L3)`
  - `03 MORFOLOGI` (`PBl7g5jbZ2vsL9q8-LBdKq1S0QDg36QV0`, 28px): `Gabung spasi/separator, pisah CamelCase, & pulihkan leetspeak kontekstual.`
  - `04 STANDARDISASI` (`PBl7g5jbZ2vsL9q8-LBdLRbhgB2XDzdrF`, 28px): `Reduksi huruf berulang, slang, huruf kecil, URL/mention, & profil.`
- Bottom Banner (`110, 715, 1700x205`):
  - `PBl7g5jbZ2vsL9q8-LBqkq46pJZLZwmcS` (`150, 742, 1610x45`, 34px bold):
    `“Gacir? Udah pasti di ρüℓAυ777.”  →  “gacor udah pasti di pulau777”  (negasi stop/jangan dilindungi)`
  - `PBl7g5jbZ2vsL9q8-LBQDJSjn4JKHvkzb` (`150, 812, 1610x70`, 26px):
    `Mekanisme per model: TF-IDF (tekan OOV & konsentrasikan IDF) • BiLSTM (jaga subkata & urutan) • IndoBERT ([UNK] 6,9001% → 0,0029%).`
- `PBl7g5jbZ2vsL9q8-LBh4hG7GPxH9yHR2` (`110, 965, 1700x32`, 26px):
  `Dua profil: lexical untuk TF-IDF/LDA (stemming Sastrawi + stopword); neural menjaga struktur kalimat BiLSTM/IndoBERT.`
- `PBl7g5jbZ2vsL9q8-LBK4DL4dLfM6yrg4` (`110, 1025, 1700x26`, 22px):
  `Sumber: src/02_normalization_pipeline.py; Bagian 2 notebook. Acuan: Bitton et al. (2022); Boucher et al. (2021).`
- **Speaker Notes (Slide 5):**
  > Pipa normalisasi dalam src/02_normalization_pipeline.py berjalan sekuensial: Lapisan 1 dan 2 (penghapusan karakter tak terlihat, font bergaya Unicode, combining marks, serta pemetaan homoglif Sirilik dan Yunani ke Latin) wajib berjalan lebih dulu agar seluruh huruf kembali ke ASCII standar sebelum Lapisan 3 menangani penggabungan spasi terpecah, pemisahan CamelCase, dan leetspeak kontekstual, lalu Lapisan 4 menstandarkan slang dan huruf berulang sambil melindungi negasi (stop, jangan, bukan) dan whitelist (sport77). Secara mekanistik, TF-IDF terbantu karena OOV menyusut dan bobot IDF terkonsentrasi pada token merek kanonis; FastText–BiLSTM mendapatkan kembali keutuhan subkata dan urutan sekuensial kalimat; sementara IndoBERT mengalami penurunan token [UNK] dari 6,9001% menjadi 0,0029% sehingga attention WordPiece bekerja utuh.

---

### Slide 6 (`PBZNXtnYjfhfK39f`) — Hasil Preprocessing: Token, OOV, `[UNK]`, Sparsity & Pemulihan Merek
- `PBZNXtnYjfhfK39f-LBSPDFsd3MJ3hSdV` (`110, 80, 1740x70`, 56px bold):
  `HASIL PREPROCESSING: TOKEN, SPARSITY & MEREK`
- **Top Compacted KPI Cards (`y=205, h=330`):** Keep 3 KPI panels (`KOSAKATA: 18.128 → 10.560 [−41,75%]`, `TOKEN OOV: 26,06% → 13,75% [−12,31 poin]`, `TOKEN [UNK]: 6,9001% → 0,0029% [5.402 → 2]`).
  - `PBZNXtnYjfhfK39f-LB0YqFZgsxjJWyW6` (24px): `Tokenizer IndoBERT (5.402 → 2 [UNK])`
- **Middle Visual Slot (`110, 555, 1700x388`):** Insert `slide10_top_tokens_comparison.png` (P/U/L/A/W/I/N fragments merging into `pulauwin 0→406`, `berkah99 0→125`, `pulau777 2→97`, `siap46 0→89`).
- **Bottom Sparsity & Takeaway (`y=958..1005`):**
  - `PBZNXtnYjfhfK39f-LBJd2MjJ0twMjkCP` (`110, 958, 1700x34`, 24px bold):
    `TF-IDF Sparsity (25.000 fitur): 99,56% → 99,69% (aktif/dok 110,31 → 78,67; kompresi positif hapus stopword & varian ejaan).`
  - *(Clear or merge `LBQpG7mg1w7JPDVh` so it does not collide with `LBJd2MjJ0twMjkCP` at `y=958..1005`.)*
  - `PBZNXtnYjfhfK39f-LBlxSYcdQH7PkLx2` (`110, 1020, 1700x26`, 21px):
    `Sumber: eda_stage1_summary.json; eda_tfidf_sparsity.json (nnz 551.571 → 393.364); gold_standard_labeled.csv (1.627 judol).`
- **Speaker Notes (Slide 6):**
  > Hasil preprocessing menunjukkan pemangkasan variasi token yang masif: kosakata whitespace profil neural turun 41,75% dari 18.128 menjadi 10.560 (dan lexical turun 53,51% menjadi 8.428), OOV rata-rata 5 fold turun dari 26,06% menjadi 13,75%, serta token [UNK] WordPiece IndoBERT menyusut dari 6,9001% (5.402 token) menjadi 0,0029% (hanya 2 dari 68.176 token). Pada matriks TF-IDF (25.000 fitur), sparsity naik tipis dari 99,56% (99,5587%) menjadi 99,69% (99,6853%) dan rata-rata fitur aktif per dokumen turun dari 110,31 menjadi 78,67 (nnz 551.571 ke 393.364); ini merupakan kompresi positif karena stopword dan varian obfuskasi dibersihkan. Di tingkat merek pada 1.627 komentar judol (tokenisasi exact-case Raw Minimal), fragmen huruf tunggal P/U/L/A/W/I/N menyatu kembali menjadi entitas merek: pulauwin naik dari 0 (atau 14 jika case-folded) menjadi 406 kemunculan, berkah99 dari 0 menjadi 125, pulau777 dari 2 menjadi 97, dan siap46 dari 0 menjadi 89.

---

### Slide 7 (`PB3bN38Mfs2yS54r`) — Hasil Analisis 1: 4 Model CV Raw vs Norm
- `PB3bN38Mfs2yS54r-LBWHDmyQzr4fzdpL` (`110, 90, 1740x74`, 58px bold):
  `HASIL ANALISIS 1: 4 MODEL CV (RAW vs NORM)`
- **Visual Slot (`110, 195, 1160x700`):** Delete old native bars/labels in `(110, 205..900)` and insert `slide13_ablation_f1_mcc.png`.
- **Right Card (`1300, 205, 510x675`, `#e8f0f4`):**
  - `PB3bN38Mfs2yS54r-LBydwRD9fk9Xv6Cm` (`1330, 225, 455x42`, 27px bold):
    `MCC: MENTAH → NORM (±SD 5 FOLD)`
  - `PB3bN38Mfs2yS54r-LB8wjvldM8sxtlNY` (`1330, 285, 455x82`, 24px):
    `IndoBERT: 0,9130±0,0193 → 0,9539±0,0128\nΔMCC +0,0409  |  F1: 0,9411 → 0,9687`
  - `PB3bN38Mfs2yS54r-LBcxy5lFnTdps8nQ` (`1330, 382, 455x82`, 24px bold):
    `TF-IDF–SVM: 0,8887±0,0164 → 0,9406±0,0081\nΔMCC +0,0519 (Terbesar!) | F1 → 0,9597`
  - `PB3bN38Mfs2yS54r-LBCfwzYHWbGv2lrq` (`1330, 479, 455x82`, 24px):
    `BiLSTM: 0,8784±0,0202 → 0,9291±0,0175\nΔMCC +0,0507  |  F1: 0,9166 → 0,9514`
  - `PB3bN38Mfs2yS54r-LBvZTchp6SsnmhLX` (`1330, 576, 455x82`, 24px):
    `TF-IDF–MLP: 0,8657±0,0142 → 0,9142±0,0098\nΔMCC +0,0485  |  F1: 0,9084 → 0,9418`
  - *(Add text block at `1330, 675, 455x185`, 22px)*:
    `StratifiedGroupKFold (4.675 grup, 0 bocor) + class weighting + MCC cegah bias kelas & template.\n\nMengapa SVM ΔMCC terbesar (+0,0519)? Fitur linear paling rapuh pada obfuskasi mentah, lalu melonjak saat token disatukan (SD turun 0,0164→0,0081).`
- `PB3bN38Mfs2yS54r-LBVvpxbS3jMjc9qD` (`110, 950, 1710x40`, 31px bold):
  `INDOBERT TERTINGGI (MCC 0,9539 | F1 0,9687)  •  SVM RAIH ΔMCC TERBESAR (+0,0519)`
- `PB3bN38Mfs2yS54r-LBYBlYFJPpkBPt5N` (`110, 1020, 1720x27`, 22px):
  `Sumber: ablation_summary_table.csv; cv_splits_summary.json (4.675 grup, 0 bocor). Pemilihan epoch BiLSTM/IndoBERT di fold uji.`
- **Speaker Notes (Slide 7):**
  > Evaluasi 5-fold StratifiedGroupKFold (4.675 grup unik dengan 0 kebocoran antar-fold, pembobotan kelas seimbang, dan metrik utama MCC untuk ketidakseimbangan kelas 67,5% vs 32,5%) membuktikan bahwa normalisasi menaikkan skor seluruh keempat model secara konsisten. IndoBERT mencapai puncak kinerja dengan MCC 0,9539±0,0128 (+0,0409) dan F1 0,9687±0,0089. Namun peningkatan MCC terbesar diraih oleh TF-IDF–SVM sebesar +0,0519 (dari 0,8887±0,0164 menjadi 0,9406±0,0081; F1 0,9241 ke 0,9597) karena model linear sangat bergantung pada pemulihan kata kunci kanonis. FastText–BiLSTM (+0,0507 MCC) dan TF-IDF–MLP (+0,0485 MCC) juga membaik signifikan. Sebagai catatan juga dari analisis FastText (eda_fasttext_nearest_neighbors.csv), kemiripan subkata memicu jebakan pada kata aman seperti sport77↔sports (0,9100) dan deposit↔depok (0,8087), sehingga konteks kalimat dan whitelist tetap krusial.

---

### Slide 8 (`PBCGqrRgwg5mMBZs`) — Hasil Analisis 2: Uji Eksternal X & TikTok
- `PBCGqrRgwg5mMBZs-LBR7RVqkCQ2Px5tJ` (`110, 90, 1740x69`, 58px bold):
  `HASIL ANALISIS 2: UJI EKSTERNAL X & TIKTOK`
- `PBCGqrRgwg5mMBZs-LBBLV2BXkTqry49S` (`110, 195, 1740x39`, 32px):
  `240 teks lintas platform (tanpa training ulang)  •  135 X (72+ / 63−)  •  105 TikTok (8+ / 97−)`
- **Visual Slot (`110, 260, 1120x640`):** Delete old native bars/labels in `(110, 245..900)` and insert `slide14_external_breakdown.png`.
- **Right Card (`1270, 260, 540x640`, `#bbd6e1`):**
  - `PBCGqrRgwg5mMBZs-LBB954z2cyWFTzKs` (`1300, 285, 480x38`, 27px bold):
    `X vs TIKTOK & ANOMALI INDOBERT`
  - `PBCGqrRgwg5mMBZs-LBrbrN2X9Ftvw4qh` (`1300, 338, 480x56`, 44px bold):
    `SVM: F1 0,8451`
  - `PBCGqrRgwg5mMBZs-LBxRGf0GHvmd7TXz` (`1300, 402, 480x145`, 23px):
    `Agregat: MCC 0,7943 | P 0,9677 | R 0,7500\n• X (135 teks): SVM 0,8750 | BiLSTM 0,7368 | MLP 0,7080 | IndoBERT 0,6847\n• TikTok (105 teks): SVM 0,5714 | IndoBERT 0,4000 | BiLSTM 0,3333`
  - `PBCGqrRgwg5mMBZs-LBlWDxQ3j1lBgKZL` (`1300, 575, 480x285`, 24px):
    `ANOMALI INDOBERT (F1 0,6612 | MCC 0,6184):\nPrecision 0,9756 vs Recall 0,5000 (40/80 positif terlewat), padahal ROC-AUC = 0,9781 (PR-AUC 0,9427)!\n\nPenyebab: ambang default 0,50 terlalu tinggi saat domain shift gaya teks X & TikTok tanpa kalibrasi ulang.`
- `PBCGqrRgwg5mMBZs-LBfRZqYvH8SxXWx7` (`110, 940, 1720x36`, 30px bold):
  `Di luar YouTube, TF-IDF–SVM paling tangguh (F1 0,8451); IndoBERT butuh kalibrasi ambang probabilitas.`
- `PBCGqrRgwg5mMBZs-LBk7ZCST6Gyr0hMj` (`110, 995, 1730x31`, 25px):
  `Catatan: TikTok hanya memiliki 8 sampel positif (7,6%), sehingga hasil subset TikTok bersifat indikatif.`
- `PBCGqrRgwg5mMBZs-LBSDBY06mSSf9fg0` (`110, 1040, 1720x25`, 21px):
  `Sumber: external_test_results.json; external_test_set.csv (ambang tetap 0,50).`
- **Speaker Notes (Slide 8):**
  > Saat diuji tanpa pelatihan ulang pada 240 komentar eksternal dari X (135 teks: 72 judol, 63 nonjudol) dan TikTok (105 teks: 8 judol, 97 nonjudol), peringkat model berubah. TF-IDF–SVM terkalibrasi unggul jauh dengan F1 agregat 0,8451 dan MCC 0,7943 (X: F1 0,8750; TikTok: F1 0,5714), mengungguli FastText–BiLSTM (F1 0,6984), TF-IDF–MLP (0,6667), dan IndoBERT (0,6612). Mengapa IndoBERT turun? Meski Precision-nya sangat tinggi (0,9756), Recall-nya anjlok ke 0,5000 (40 dari 80 positif terlewat), padahal ROC-AUC IndoBERT tetap 0,9781. Artinya kemampuan pemeringkatan IndoBERT tetap kuat, namun threshold tetap 0,50 belum dikalibrasi ulang menghadapi domain shift gaya bahasa X dan TikTok.

---

### Slide 9 (`PBmvSsYdlDhdtxgf`) — Hasil Analisis 3: Modus Bot (LDA & Clustering) + Ringkasan Galat OOF
- `PBmvSsYdlDhdtxgf-LBs5yMkJKpbXmrZZ` (`110, 85, 1740x74`, 54px bold):
  `HASIL ANALISIS 3: MODUS BOT (LDA/KLASTER) & GALAT OOF`
- **Visual Slot (`110, 210, 960x602`):** Replace left card `PBmvSsYdlDhdtxgf-LBtNT93vGWv73cNM` and its text elements with `slide15_lda_clustering.png`.
- **Right Card (`1100, 210, 710x602`, `#e8f0f4`):**
  - Header 1 (`1130, 228, 650x36`, 25px bold):
    `7 TOPIK LDA (K=7, C_v=0,45955 | n=1.624/1.627*)`
  - Body 1 (`1130, 268, 650x235`, 21px):
    `• T0 (13,5% | 219): Spam Merek Umum (pulauwin, gara, cuan)\n• T1 (13,1% | 213): Hype Kemenangan Slot (pulau777, main, jp)\n• T2 (15,4% | 250): Ajakan Registrasi & CTA (rudahoki, rezeki, daftar)\n• T3 (10,2% | 166): Promosi Togel Angka (siap46, dora77, hasil)\n• T4 (18,0% | 292): Promosi Togel & Narasi (berkah99, mona4d, tagih)\n• T5 (13,9% | 225): Testimoni Deposit/WD (pulauwin, jamin, wd)\n• T6 (15,9% | 259): Testimoni WD & Gacor (alexis17, gacor, maxwin)`
  - Header 2 (`1130, 525, 650x34`, 24px bold):
    `KLASTERISASI (1.627 POSITIF, TF-IDF + SVD 50D)`
  - Body 2 (`1130, 565, 650x220`, 22px):
    `• K-Means (k=8): Sil 0,1165, 0% noise — tema masih bertumpuk.\n• DBSCAN (eps=0,3, min=10): 94,28% noise (1.534 dok); Sil 0,8523 menyesatkan karena hanya mengukur 5,72% (93 dok) template bot sangat seragam.`
- **Bottom Banner (`110, 845, 1700x135`, `#bbd6e1`):**
  - Line 1 (`140, 860, 1640x40`, 24px bold):
    `GALAT OOF (4 MODEL × 5.000 = 20.000 PREDIKSI): 993 → 574 (−42,20% | FN 586→354, FP 407→220)  •  obfuscated_fn: 407 → 188 (IndoBERT 57→15, SVM 108→42)`
  - Line 2 (`140, 912, 1640x52`, 22px):
    `Sisa galat: implicit_context_fn (IndoBERT 37) & FP slang/kritik — contoh FP SVM: “Wkwkwk, slot itu setiingan, yg dikasih maxwin itu emang dikasjh bukan hoki” (Gold 0 → Pred 1).`
- `PBmvSsYdlDhdtxgf-LBsbzyGDsbsWhqZG` (`110, 1020, 1730x26`, 21px):
  `Sumber: lda_coherence_summary.json (*3 dok kosong pasca-BoW no_below=2, no_above=0,85); clustering_comparison.json; error_analysis_summary.json.`
- **Speaker Notes (Slide 9):**
  > Pada analisis modus bot menggunakan LDA (profil lexical, K=2..8), jumlah topik optimal adalah K=7 dengan koherensi C_v 0,45955 pada 1.624 dari 1.627 dokumen positif (3 dokumen kosong setelah filter BoW no_below=2, no_above=0,85). Ketujuh topik memetakan modus spam merek umum, hype slot, ajakan daftar/CTA, promosi togel/narasi ketagihan, serta testimoni WD dan gacor/maxwin. Pada klasterisasi (1.627 penuh), K-Means k=8 menghasilkan Silhouette 0,1165 dengan 0% noise, sedangkan DBSCAN mencatat Silhouette 0,8523 yang menyesatkan karena 94,28% data dibuang sebagai noise dan skor hanya dihitung atas 5,72% (93 dokumen) template bot yang hampir identik. Sementara itu pada analisis galat OOF lintas 4 model × 5.000 komentar (20.000 prediksi per varian), total error turun 42,20% dari 993 (586 FN, 407 FP) menjadi 574 (354 FN, 220 FP), terutama berkat anjloknya obfuscated_fn dari 407 menjadi 188 (IndoBERT 57→15, SVM 108→42). Sisa galat didominasi promosi implisit serta FP pada kritik anti-judi seperti kutipan di bawah.

---

### Slide 10 (`PBX875P5ljwBfm7M`) — Hasil Analisis 4: Efisiensi Cell 27 + RAM/VRAM/Disk & Demo Moderasi
- `PBX875P5ljwBfm7M-LBBtTbNBmHmRTvyf` (`110, 90, 1730x74`, 58px bold):
  `HASIL ANALISIS 4: EFISIENSI & DEMO MODERASI`
- **Left Table (`110, 230, 1100x530`, 4 columns — or 5 columns if split):**
  - Header (`140, 265, 1050x36`, 23px bold):
    `MODEL` | `P50 / P95 (ms)` | `TEKS/S` | `RAM / VRAM / DISK`
  - Row 1: `TF-IDF–SVM (CPU)` | `14,80 / 23,02` | `760,98` | `568,8 / 0 / 1,45 MB`
  - Row 2: `TF-IDF–MLP (GPU)` | `10,02 / 15,44` | `546,80` | `870,6 / 36,8 / 25,42 MB`
  - Row 3: `FastText–BiLSTM` | `7,24 / 13,20` | `663,45` | `1.041,2 / 60,0 / 49,82 MB`
  - Row 4: `IndoBERT (GPU)` | `17,85 / 28,81` | `288,74` | `1.219,1 / 615,5 / 475,41 MB`
- **Right Visual Slot (`1238, 233, 570x500`):** Delete old right demo card/text (`LBBX942Sk4sm9W9F`..`LB7v24vHCV8Rxzkl`) and insert `slide17_demo_moderation.png`.
- Demo caption (`1240, 742, 570x72`, 21px):
  `UI Streamlit (tfidf_svm p=0,8527); uji 5 sampel IndoBERT (Cell 28): 4/5 tepat, Sport77 masih FP (p=0,9931).`
- `PBX875P5ljwBfm7M-LBCxkHx3vKjPR0qg` (`110, 865, 1740x36`, 28px bold):
  `200 teks • warmup 20 • batch 32 • RTX 4060 Laptop (8 GB) & Intel CPU (20 thread)`
- `PBX875P5ljwBfm7M-LBzf3b8W4BMFLHRt` (`110, 935, 1740x34`, 27px):
  `SVM paling hemat (1,45 MB, 0 VRAM, 760,98 teks/s); IndoBERT butuh 475,41 MB disk & 615,45 MB VRAM.`
- `PBX875P5ljwBfm7M-LBS2f3VhHQ0Q1ZyM` (`110, 1020, 1740x27`, 21px):
  `Sumber: Run terbaru 11 Des 2026 (Cell 27 notebook). JSON statis 10 Des (4,13/2,91/3,18/9,01 ms P50) mencerminkan run awal; disk & VRAM identik.`
- **Speaker Notes (Slide 10):**
  > Benchmark terisolasi per model (200 teks, warmup 20, latensi batch-1 E2E mencakup normalisasi 4 lapis, throughput batch-32) menggunakan data terbaru 11 Desember 2026 di Cell 27 notebook. FastText–BiLSTM mencatat P50 E2E terendah (7,24 ms), sementara TF-IDF–SVM di CPU meraih throughput tertinggi (760,98 teks/detik) dengan ukuran disk hanya 1,45 MB dan 0 VRAM. Sebaliknya, IndoBERT membutuhkan 475,41 MB disk dan 615,45 MB VRAM dengan throughput 288,74 teks/detik. Catatan audit: file deployment_benchmark.json pada commit 10 Des masih mencatat run lebih awal (P50 4,13 / 2,91 / 3,18 / 9,01 ms) karena commit notebook 11 Des tidak meng-commit ulang JSON tersebut, namun ukuran disk dan VRAM identik. Di sebelah kanan adalah tangkapan layar nyata prototipe Streamlit (app/demo_moderator.py) yang membedah transformasi Lapis 1–4; pada uji 5 komentar Cell 28 dengan IndoBERT, 4 kasus terklasifikasi benar dan komentar olahraga Sport77 masih memicu false positive (p=0,9931).

---

### Slide 11 (`PBY89KTPzFSGPMS0`) — Kesimpulan, Saran & Penutup
- `PBY89KTPzFSGPMS0-LBJ4fZq75KywRY4X` (`110, 90, 1730x75`, 60px bold):
  `KESIMPULAN, SARAN & PENUTUP`
- Left Card `PBY89KTPzFSGPMS0-LBP7hmqTMS9VpbLh` (`110, 235, 800x535`, `#dceaf0`):
  - `PBY89KTPzFSGPMS0-LB2YxQrfzB2Yzrgz` (`150, 265, 730x46`, 34px bold):
    `KESIMPULAN (JAWABAN Q1–Q3)`
  - `PBY89KTPzFSGPMS0-LBqtRXNzrSwy3kGM` (`150, 330, 730x420`, 27px):
    `01  Normalisasi Bantu 4 Model: OOV turun 26,06%→13,75%, [UNK] →0,0029%, galat OOF −42,20%, & MCC naik +0,0409 s.d. +0,0519.\n\n02  Ketangguhan Bergantung Domain: IndoBERT tertinggi di YouTube (MCC 0,9539); TF-IDF–SVM paling tahan di X/TikTok (F1 0,8451).\n\n03  Rekomendasi Deployment: SVM+Norm (1,45 MB, 0 VRAM, 760,98 teks/s) untuk real-time CPU; IndoBERT+kalibrasi ambang untuk audit GPU.`
- Right Card `PBY89KTPzFSGPMS0-LBMz8tQphCWPRC34` (`1010, 235, 800x535`, `#bbd6e1`):
  - `PBY89KTPzFSGPMS0-LBgLQ8wHCf1KxKTC` (`1050, 265, 730x46`, 34px bold):
    `SARAN & TINDAK LANJUT`
  - `PBY89KTPzFSGPMS0-LBGQzJxjy9SbHDLG` (`1050, 330, 730x420`, 27px):
    `01  Validasi & Kalibrasi: Pisahkan pemilihan epoch dari fold uji (nested CV), latih FastText train-only, & kalibrasi ambang IndoBERT (<0,50).\n\n02  Data Eksternal & Normalizer: Tambah sampel positif TikTok (>8) & perbaiki aturan agar angka/timestamp tidak menyatu (depo50/0535).\n\n03  Moderasi Berjenjang: Tinjau ulang slang olahraga (Sport77) & kritik antijudi lewat human-in-the-loop sebelum aksi otomatis.`
- `PBY89KTPzFSGPMS0-LBfVcG81PV5ssth8` (`110, 845, 1700x60`, 50px bold):
  `TERIMA KASIH • DISKUSI`
- `PBY89KTPzFSGPMS0-LBml2m7bZn03qmtW` (`110, 945, 1680x36`, 22px bold):
  `REPOSITORI: https://github.com/ZeroCraft12/Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online.git`
- `PBY89KTPzFSGPMS0-LBtQ1mKf47QqvqH2` (`110, 1020, 1700x28`, 23px):
  `Capaian sampai 11 Desember 2026 • Kelompok 9 — S1 Sains Data UNESA.`
- **Speaker Notes (Slide 11):**
  > Sebagai kesimpulan akhir: pertama, normalisasi 4 lapis terbukti meningkatkan performa keempat model secara konsisten dan menekan galat OOF hingga 42,20%. Kedua, IndoBERT unggul pada data in-domain YouTube (MCC 0,9539), namun TF-IDF–SVM jauh lebih tangguh pada uji eksternal lintas platform (F1 0,8451) dan paling efisien (1,45 MB, 0 VRAM), sehingga kami merekomendasikan arsitektur hybrid: SVM+Normalisasi untuk penyaringan real-time di CPU, dan IndoBERT terkalibrasi ambangnya untuk audit GPU dengan pendampingan human-in-the-loop. Sebagai saran tindak lanjut: terapkan nested validation serta kalibrasi threshold IndoBERT, perluas data positif TikTok dan sempurnakan aturan timestamp/angka di normalizer, serta audit kasus batas olahraga dan kritik anti-judi. Terima kasih atas perhatiannya, kami buka sesi diskusi.
