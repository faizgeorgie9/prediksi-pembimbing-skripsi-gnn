# Prediksi Hubungan Pembimbing-Karya Tulis Akhir pada Knowledge Graph Repositori Skripsi Rumpun INFOKOM FT UNESA Menggunakan Heterogeneous Graph Neural Network

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Graf Sains Data** S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

**Kelas:** `2023 D` (Kelompok 4)  
**Tim Pengembang:**
- **Ketua:** Moch. Faiz Febriawan (`23031554068`)
- **Anggota 1:** M. Raihan Firdaus (`23031554164`)
- **Anggota 2:** Lofian Rafi Qurotul Ain (`23031554221`)
- **Anggota 3:** Muhammad Abdillah Caesar (`23031554245`)

---

## Deskripsi Proyek

Penentuan dosen pembimbing skripsi di perguruan tinggi kerap masih bergantung pada preferensi subjektif atau keterpusatan pada segelintir dosen populer, sementara pencocokan teks biasa mengabaikan struktur relasi akademik antar-karya, kata kunci topik, dan program studi. Proyek ini memodelkan metadata skripsi **rumpun Infokom Fakultas Teknik UNESA** (S1 Teknik Informatika dan S1 Sistem Informasi) menjadi **Directed Heterogeneous Knowledge Graph** berbasis struktur graf non-NLP (tanpa TF-IDF pada simpul `Karya` dan `Dosen`) untuk memprediksi kesesuaian dosen pembimbing tunggal (**`dibimbing_oleh`**) pada skema **Inductive Link Prediction** berbasis waktu (*temporal split*).

### Pembaruan & Desain Metodologi Terbaru
1. **Pemodelan Pembimbing Tunggal (1 Skripsi = 1 Dosen Pembimbing):** Selaras dengan proses bisnis S1 Teknik Informatika dan S1 Sistem Informasi FT UNESA, graf menggunakan relasi target tunggal `dibimbing_oleh`, membersihkan `2` *noise* metadata HTML (`metatags generator`), membuang `1` baris anomali tautan OJS eksternal non-UNESA (`0030/FT-INF/2023`), serta melakukan normalisasi gelar, pengulangan nama, alias, dan `RapidFuzz >= 88` (`59` varian penulis OJS -> `31` dosen tunggal kanonik UNESA pada kolom `pembimbing_canon`).
2. **Pelengkapan `87` Kata Kunci Kosong 2 Tahap (`88,70% -> 100%`, Bebas *Leakage*):** Tahap 1 mencocokkan kamus khusus data latih `2021-2024` (`1.642` istilah -> memenuhi `83` karya) dan Tahap 2 melengkapi `4` karya dengan kecocokan `< 3` dari istilah spesifik judul lokal, disertai tabel bukti *Before vs After* (`output/tabel_bukti_before_after.csv`) dan contoh konkret (`output/tabel_contoh_fallback_katakunci.csv`).
3. **Dokumentasi Fitur Eksplisit & Komparasi 3 Skema Fitur Simpul `Dosen`:** Menyajikan tabel definisi fitur eksplisit seluruh 4 simpul (`output/tabel_definisi_fitur_simpul.csv`) serta membandingkan secara empiris 3 representasi simpul `Dosen` bebas *leakage*:
   - **`Learnable Node Embedding`** (`nn.Embedding(31, hidden_dim)`)
   - **`One-Hot / Multi-Hot All Keywords`** (`1.661` kata kunci Training `2021-2024`)
   - **`One-Hot / Multi-Hot Filtered Keywords`** (`327` kata kunci Training dengan `freq >= 2`, reduksi dimensi `80,3%`)
4. **Matriks Eksperimen 17 Model & *Inductive Edge-Masking*:** Menguji **4 arsitektur graf** (`Hetero-GAE`, `Hetero-VGAE`, `Hetero-SAGEConv`, `Hetero-GATv2Conv`) x **3 skema fitur dosen** (`12` model) + **1 model *Hyperparameter Tuning*** (*grid search* 6 konfigurasi berbasis Validation 2025) dengan *Inductive Edge-Masking* 50% dan *Single Edge Decoder*, dibandingkan secara seragam terhadap **4 Baseline Graf Klasik** (*Popularity*, *Meta-Path Common Neighbors*, *Heterogeneous Adamic-Adar*, dan *Personalized PageRank*).

---

## Ringkasan Dataset, Graf, & ENA (Rumpun Infokom FT UNESA)

- **Dataset mentah:** `3.680` baris x `27` kolom lintas `13` program studi Fakultas Teknik UNESA (`data/raw_skripsi_ft_unesa.csv`).
- **Dataset bersih (`2021-2026`):** `770` karya valid (`S1 Sistem Informasi = 389 [50,5%]`, `S1 Teknik Informatika = 381 [49,5%]`; `1` anomali OJS eksternal dibuang; `0` duplikat; `0` *text leakage* setelah *masking* `13 -> 0`; `0` kata kunci kosong).
- **Pembagian Kronologis (*Temporal Split*):**
  - **Training (`2021-2024`):** `426` karya (`55,3%`), `27` dosen unik
  - **Validation (`2025`):** `144` karya (`18,7%`), `144` *warm-start* (`0` *cold-start*)
  - **Testing (`2026`):** `200` karya (`26,0%`), `188` *warm-start* & `12` *cold-start* (`4` dosen baru SI UNESA)
- **Ontologi & Statistik Graf (`HeteroData`, 4 Simpul & 4 Relasi Utama + 4 *Reverse Edges*):**
  - **4 Jenis Simpul (`3.541` utuh / `2.116` latih):** `Karya` (`770`, 6 fitur non-NLP), `Dosen` (`31` individu: `27` warm / `4` cold-start; `x_onehot_all [31, 1661]`, `x_onehot_filt [31, 327]`, `is_seen_in_train`, & `nn.Embedding`), `Kata Kunci` (`2.738`, 3 fitur latih + `nn.Embedding`), `Program Studi` (`2`, 4 fitur).
  - **4 Jenis Busur Utama (+ 4 *reverse edges* untuk *message passing*):** `memiliki` (`4.649`), `dimiliki_oleh` (`770`), `bagian_dari` (`39` latih / `46` total), dan target tunggal `dibimbing_oleh` (`770`: `426` latih / `144` val / `200` uji).
  - **Hasil ENA (Subgraf Latih 4 Simpul & 4 Relasi):** `1` *Connected Component* (`100%`), `Diameter = 6`, `Avg Shortest Path = 4,118`; *Sparsity* `Karya - Dosen` global `96,77%` (`1 : 30,0`), intra-prodi `95,65%` (`1 : 22,0`); *Homophily Rate* prodi pada `dibimbing_oleh` sebesar `90,14%` (heterofili `9,86%`, `12` dosen lintas prodi di Training / `15` total).

---

## Ringkasan Leaderboard Final 17 Model (Target Tunggal `dibimbing_oleh`)

Evaluasi dilakukan secara seragam terhadap **seluruh kandidat dosen intra-prodi** (`22` TI, `24` SI) menggunakan *tie-aware expected rank* (`cross-check 04 vs 05` identik dengan `max |dMRR| = 0.00e+00`):

### Validation Set (`2025`, N = 144, `0` Cold-Start) - Ringkasan Model Utama

| Kategori / Skema Fitur | Model | Hits@1 | Hits@3 | Hits@5 | MRR | ROC-AUC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **One-Hot Filtered (Tuned)** | **Hetero-GAE (One-Hot Filtered - Tuned)** | **0.3056** | 0.5417 | 0.6875 | **0.4717** | 0.8053 | 0.1669 |
| One-Hot Filtered (`327`) | Hetero-GAE (One-Hot Filtered) | 0.2917 | **0.5694** | **0.7431** | 0.4715 | 0.7973 | 0.1611 |
| **Learnable Embedding** | **Hetero-GAE (Embedding)** | 0.2778 | 0.5417 | 0.7361 | 0.4633 | **0.8354** | **0.2087** |
| One-Hot Filtered (`327`) | Hetero-VGAE (One-Hot Filtered) | 0.2917 | 0.5417 | 0.7083 | 0.4632 | 0.7753 | 0.1360 |
| One-Hot All (`1.661`) | Hetero-VGAE (One-Hot All) | 0.2569 | 0.5556 | 0.6597 | 0.4449 | 0.7979 | 0.1448 |
| One-Hot All (`1.661`) | Hetero-GAE (One-Hot All) | 0.2431 | 0.5417 | 0.7431 | 0.4419 | 0.8207 | 0.1542 |
| Learnable Embedding | Hetero-VGAE (Embedding) | 0.2778 | 0.4653 | 0.6458 | 0.4402 | 0.7982 | 0.1472 |
| Learnable Embedding | Hetero-SAGEConv (Embedding) | 0.2708 | 0.4861 | 0.6597 | 0.4371 | 0.7995 | 0.1798 |
| Learnable Embedding | Hetero-GATv2Conv (Embedding) | 0.2708 | 0.5069 | 0.6597 | 0.4357 | 0.7949 | 0.1683 |
| Baseline Graf Klasik | Popularity (Intra-Prodi) | 0.1597 | 0.5625 | 0.7431 | 0.4089 | 0.8167 | 0.1746 |
| Baseline Graf Klasik | Personalized PageRank (PPR) | 0.1944 | 0.5139 | 0.7083 | 0.4054 | 0.8188 | 0.1662 |
| Baseline Graf Klasik | Hetero Adamic-Adar | 0.1736 | 0.4444 | 0.5625 | 0.3587 | 0.7181 | 0.1834 |
| Baseline Graf Klasik | Meta-Path Common Neighbors | 0.1597 | 0.4444 | 0.5347 | 0.3531 | 0.7122 | 0.1512 |

### Testing Set (`2026`, N = 200, `188` Warm + `12` Cold-Start) - Ringkasan Model Utama

| Kategori / Skema Fitur | Model | Hits@1 | Hits@3 | Hits@5 | MRR | ROC-AUC | MRR_warm | MRR_cold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Graf Klasik | Popularity (Intra-Prodi) | 0.1600 | **0.4300** | **0.5850** | **0.3448** | 0.7257 | **0.3638** | 0.0476 |
| Baseline Graf Klasik | Personalized PageRank (PPR) | 0.1550 | 0.4050 | 0.5750 | 0.3432 | 0.7250 | 0.3623 | 0.0444 |
| **One-Hot Filtered (`327`)** | **Hetero-GAE (One-Hot Filtered)** | 0.1500 | 0.3800 | 0.5550 | **0.3299** | 0.7182 | **0.3467** | 0.0664 |
| Learnable Embedding | Hetero-VGAE (Embedding) | 0.1300 | 0.3550 | 0.5000 | 0.3166 | 0.7354 | 0.3316 | 0.0806 |
| **Learnable Embedding** | **Hetero-GAE (Embedding)** | 0.1350 | 0.3250 | 0.5350 | 0.3130 | **0.7422** | 0.3286 | 0.0689 |
| One-Hot Filtered (`327`) | Hetero-SAGEConv (One-Hot Filtered) | **0.1850** | 0.2800 | 0.4800 | 0.3109 | 0.6692 | 0.3274 | 0.0515 |
| One-Hot Filtered (Tuned) | Hetero-GAE (One-Hot Filtered - Tuned) | 0.1400 | 0.3350 | 0.5400 | 0.3104 | 0.6971 | 0.3273 | 0.0444 |
| One-Hot Filtered (`327`) | Hetero-VGAE (One-Hot Filtered) | 0.1400 | 0.3500 | 0.5700 | 0.3098 | 0.6720 | 0.3265 | 0.0474 |
| Learnable Embedding | Hetero-GATv2Conv (Embedding) | 0.1500 | 0.3000 | 0.5050 | 0.3066 | 0.7195 | 0.3190 | **0.1114** |
| Baseline Graf Klasik | Hetero Adamic-Adar | 0.1550 | 0.3250 | 0.4000 | 0.3048 | 0.6471 | 0.3196 | 0.0726 |
| One-Hot All (`1.661`) | Hetero-VGAE (One-Hot All) | 0.1200 | 0.3650 | 0.5100 | 0.3042 | 0.7004 | 0.3201 | 0.0549 |
| Baseline Graf Klasik | Meta-Path Common Neighbors | 0.1300 | 0.3100 | 0.4000 | 0.2902 | 0.6418 | 0.3041 | 0.0726 |

*(Tabel lengkap seluruh 17 model tersedia di `output/leaderboard_final_semua_model.csv`.)*

### Sintesis Temuan Utama
1. **Dominasi GNN/Autoencoder pada Validation (2025):** Sebanyak `11` model GNN/GAE mengalahkan seluruh baseline graf klasik pada Validation 2025 (`MRR 0.4717` vs `0.4089`, lonjakan `Hits@1` hampir `2x` dari `0.1597` menjadi `0.3056`).
2. **Komparasi Empiris `Embedding` vs `One-Hot All` vs `One-Hot Filtered`:** `One-Hot All` (`1.661` fitur) konsisten tertinggal akibat *curse of dimensionality* (`1.334` kata kunci hanya muncul 1x di Training). Penyaringan frekuensi `freq >= 2` (`One-Hot Filtered`, `327` fitur) meningkatkan pemeringkatan Top-K secara tajam (`Hetero-GAE`: `Val MRR 0.4715`, `Test MRR 0.3299`), sementara `Learnable Embedding` menghasilkan generalisasi diskriminatif global tertinggi (`Val ROC-AUC 0.8354`, `Test ROC-AUC 0.7422`) dan stabil di semua 4 arsitektur.
3. **Efek *Temporal Shift* & *Cold-Start* pada Testing (2026):** Pada jeda 2 tahun pasca-latih, `Hetero-GAE (Embedding)` tetap mencetak `ROC-AUC` terbaik (`0.7422`) dan `Hetero-SAGEConv (One-Hot Filtered)` mencetak `Hits@1` terbaik (`0.1850`), sementara kuatnya `Popularity` pada `MRR` mencerminkan bias penumpukan beban bimbingan riil pada segelintir dosen senior.

---

## Struktur Repositori

```text
├── notebooks/
│   ├── 01_scraping_digilib_ojs.ipynb          # Scraping dua tahap Digilib UNESA (FT) & artikel OJS
│   ├── 02_eda_dan_preprocessing.ipynb         # Pembersihan pembimbing tunggal, masking leakage, fallback 2 tahap, bukti Before-After
│   ├── 03_ena_dan_konstruksi_graf.ipynb       # ENA 4 simpul/4 relasi, tabel definisi fitur eksplisit, & konstruksi HeteroData
│   ├── 04_modeling_gnn_dan_autoencoder.ipynb  # Matriks 3 skema fitur dosen x 4 arsitektur GNN/GAE + Hyperparameter Tuning
│   └── 05_baseline_dan_evaluasi.ipynb         # 4 Baseline graf klasik, leaderboard final 17 model, & studi kasus Top-5
├── data/
│   ├── raw_skripsi_ft_unesa.csv               # Dataset mentah hasil scraping FT UNESA (3.680 baris)
│   ├── clean_skripsi_infokom_unesa.csv        # Dataset bersih Infokom pembimbing tunggal (770 baris, 31 dosen, 0 kosong)
│   ├── graph_infokom_heterodata.pt            # Objek graf PyTorch Geometric (4 simpul, 4 relasi + 4 reverse edges)
│   └── node_mappings.json                     # Pemetaan ID 4 simpul, roster intra-prodi, kosakata One-Hot, & metadata fitur
├── output/
│   ├── 01_kelengkapan_kolom.png .. 09_leaderboard_final_semua_model.png
│   ├── ena_01_degree_distribution.png, ena_02_jaringan_dosen_katakunci.png, ena_03_subgraf_heterogen.png
│   ├── 04_ilustrasi_arsitektur_gnn.png, 04_training_curves_gnn.png, 04_perbandingan_skema_fitur_dosen.png
│   ├── predictions/                           # 34 file prediksi JSON standar (17 model x 2 split)
│   └── *.csv                                  # Tabel Before-After, contoh fallback, definisi fitur, ENA, tuning, & leaderboard 17 model
├── requirements.txt
└── README.md
```

## Cara Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Jalankan notebook secara berurutan di folder `notebooks/` (`02` -> `03` -> `04` -> `05`) menggunakan Jupyter Lab atau VS Code.

---

## Referensi

- Fu, X., & King, I. (2024). MECCH: Metapath context convolution-based heterogeneous graph neural networks. *Neural Networks*, *170*, 266-275. https://doi.org/10.1016/j.neunet.2023.11.030
- Li, M., & Xie, X. (2026). Identifying scientific collaboration opportunities based on heterogeneous hypergraph link prediction. *Journal of King Saud University Computer and Information Sciences*, *38*(3), 82. https://doi.org/10.1007/s44443-026-00474-3
- Liao, W., Zhu, Y., Li, Y., Zhang, Q., Ou, Z., & Li, X. (2025). RevGNN: Negative sampling enhanced contrastive graph learning for academic reviewer recommendation. *ACM Transactions on Information Systems*, *43*(1), 1-26. https://doi.org/10.1145/3679200
- Wijanto, M. C., Rachmadiany, R., & Karnalim, O. (2020). Thesis supervisor recommendation with representative content and information retrieval. *Journal of Information Systems Engineering and Business Intelligence*, *6*(2), 143-150. https://doi.org/10.20473/jisebi.6.2.143-150
- Xie, X., Wu, J., Xiang, M., Tang, J., & Sheng, Y. (2025). DHGNN: A dynamic heterogeneous graph neural network for interpretable inventor collaboration prediction. *Journal of King Saud University Computer and Information Sciences*, *37*(8), 245. https://doi.org/10.1007/s44443-025-00255-4
- Ye, Z., Kumar, Y. J., Sing, G. O., Song, F., & Wang, J. (2022). A comprehensive survey of graph neural networks for knowledge graphs. *IEEE Access*, *10*, 75729-75741. https://doi.org/10.1109/ACCESS.2022.3191784
