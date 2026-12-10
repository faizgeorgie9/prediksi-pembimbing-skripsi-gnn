# Prediksi Hubungan Pembimbing-Karya Tulis Akhir pada Knowledge Graph Repositori Skripsi Fakultas Teknik UNESA Menggunakan Heterogeneous Graph Neural Network

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Graf Sains Data** S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

**Kelas:** `2023 D` (Kelompok 4)  
**Tim Pengembang:**
- **Ketua:** Moch. Faiz Febriawan (`23031554068`)
- **Anggota 1:** M. Raihan Firdaus (`23031554164`)
- **Anggota 2:** Lofian Rafi Qurotul Ain (`23031554221`)
- **Anggota 3:** Muhammad Abdillah Caesar (`23031554245`)

---

## Deskripsi Proyek

Penentuan dosen pembimbing skripsi di perguruan tinggi kerap masih bergantung pada preferensi subjektif atau kuota administratif, sementara pencocokan teks biasa mengabaikan relasi akademik antar-dosen dan lintas topik. Proyek ini memodelkan metadata skripsi **rumpun Infokom Fakultas Teknik UNESA** (S1 Teknik Informatika dan S1 Sistem Informasi) menjadi **Directed Heterogeneous Knowledge Graph** berfitur struktural murni (tanpa TF-IDF pada simpul `Karya` dan `Dosen`) untuk memprediksi kesesuaian Pembimbing 1 (`dibimbing_oleh_p1`) dan Pembimbing 2 (`dibimbing_oleh_p2`) pada skema **Inductive Link Prediction** berbasis waktu (*temporal split*).

### Fokus Pembaruan Fase Laporan Kemajuan
1. **Bukti Data Bersih & 3 Tahap *Preprocess*:** Normalisasi `RapidFuzz >= 88` (`59 -> 55` dosen unik), *masking text leakage* (`13 -> 0`), pelengkapan `87` karya tanpa kata kunci berbasis kosakata *Training* saja (`0` kata kunci kosong), dan pemisahan tegas 3 tahap *preprocess* (Data Cleaning -> Graph Construction -> GNN Input Projection).
2. **Fitur Struktural Murni Non-NLP & ENA Lengkap:** Menghapus TF-IDF dari simpul `Karya` (`6` fitur) dan `Dosen` (`12` fitur struktural graf latih: *degree*, *PageRank*, *betweenness*, *clustering*, *active year span*, proporsi prodi) serta menyajikan *Exploratory Network Analysis* (*Sparsity*, 5 *Centrality Measures*, *Homophily/Heterophily Rate*, dan 3 visualisasi graf).
3. **Variasi *Encoder* (*Graph Autoencoder*) & *Hyperparameter Tuning*:** Membandingkan **Hetero-GAE**, **Hetero-VGAE**, **Hetero-SAGEConv**, dan **Hetero-GATv2Conv** (+ *Inductive Edge-Masking* dan *Dual Edge Decoder* dengan filter `P2 != P1`) terhadap **4 Baseline Metode Graf Klasik** (*Popularity*, *Meta-Path Common Neighbors*, *Heterogeneous Adamic-Adar*, dan *Personalized PageRank*).

---

## Ringkasan Dataset, Graf, & ENA (Rumpun Infokom FT UNESA)

- **Dataset mentah:** `3.680` baris x `27` kolom lintas `13` program studi Fakultas Teknik UNESA (`data/raw_skripsi_ft_unesa.csv`).
- **Dataset bersih (`2021-2026`):** `771` karya valid (`S1 Sistem Informasi = 390 [50,6%]`, `S1 Teknik Informatika = 381 [49,4%]`, `0` duplikat, `0` *text leakage*, `0` kata kunci kosong).
- **Pembagian Kronologis (*Temporal Split*):**
  - **Training (`2021-2024`):** `427` karya (`55,4%`), `36` dosen unik
  - **Validation (`2025`):** `144` karya (`18,7%`), `143` *warm-start* & `1` *cold-start* P1
  - **Testing (`2026`):** `200` karya (`25,9%`), `187` *warm-start* & `13` *cold-start* P1
- **Ontologi & Statistik Graf (`HeteroData`):**
  - **4 Jenis Simpul (`3.569` utuh / `2.131` latih):** `Karya` (`771`, 6 fitur), `Dosen` (`55` individu, 12 fitur graf latih), `Kata Kunci` (`2.741`, 3 fitur + `nn.Embedding(32)`), `Program Studi` (`2`, 4 fitur).
  - **6 Jenis Busur Bahasa Indonesia (+ 5 *reverse edges*):** `memiliki` (`4.656`), `dimiliki_oleh` (`771`), `bagian_dari` (`49` latih / `71` total), `membimbing_bersama` (`27` pasang total / `8` pasang latih), `dibimbing_oleh_p1` (`771`: `427/144/200`), dan `dibimbing_oleh_p2` (`22`: `6/6/10` pada `15` karya).
  - **Hasil ENA:** `1` *Connected Component* (`100%`), `Diameter = 6`, `Avg Shortest Path = 4,113`; *Sparsity* global `98,13%` (`1 : 52,5`), intra-prodi `97,11%` (`1 : 33,6`); *Homophily Rate* prodi pada `dibimbing_oleh` sebesar `90,53%` (heterofili `9,47%`, `16` dosen lintas prodi TI & SI).

---

## Ringkasan Hasil Evaluasi 9 Model (Evaluasi Utama `dibimbing_oleh_p1`)

Evaluasi dilakukan terhadap **seluruh kandidat dosen intra-prodi** (`27` TI, `44` SI) menggunakan *tie-aware expected rank*:

### Validation Set (`2025`, N = 144)

| Kategori | Model | Hits@1 | Hits@3 | Hits@5 | MRR | ROC-AUC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GNN / AE (Tuned)** | **Hetero-VGAE (Tuned)** | **0.2917** | 0.5486 | 0.7500 | **0.4660** | 0.8293 | 0.1548 |
| GNN / AE | Hetero-VGAE | 0.2431 | 0.5347 | 0.7569 | 0.4391 | 0.8357 | 0.1481 |
| GNN / AE | Hetero-SAGEConv | 0.2500 | 0.4722 | 0.5903 | 0.4238 | 0.8449 | 0.1409 |
| GNN / AE | Hetero-GATv2Conv | 0.2708 | 0.4097 | 0.6319 | 0.4160 | 0.8093 | 0.1689 |
| GNN / AE | Hetero-GAE | 0.1736 | 0.5278 | 0.7500 | 0.3936 | 0.8494 | 0.1409 |
| Baseline Graf | Popularity (Intra-Prodi) | 0.1597 | **0.5625** | **0.7708** | 0.4097 | 0.8682 | 0.1757 |
| Baseline Graf | Personalized PageRank (PPR) | 0.1944 | 0.5208 | 0.7153 | 0.4053 | **0.8712** | 0.1637 |
| Baseline Graf | Hetero Adamic-Adar | 0.1736 | 0.4444 | 0.5556 | 0.3521 | 0.7407 | **0.1758** |
| Baseline Graf | Meta-Path Common Neighbors | 0.1597 | 0.4444 | 0.5278 | 0.3452 | 0.7371 | 0.1447 |

### Testing Set (`2026`, N = 200)

| Kategori | Model | Hits@1 | Hits@3 | Hits@5 | MRR | ROC-AUC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GNN / AE** | **Hetero-SAGEConv** | **0.1750** | 0.3700 | 0.4750 | 0.3330 | 0.7606 | 0.1068 |
| GNN / AE (Tuned) | Hetero-VGAE (Tuned) | 0.1300 | 0.3900 | 0.5750 | 0.3120 | 0.7317 | 0.0884 |
| GNN / AE | Hetero-VGAE | 0.1200 | 0.4150 | 0.5700 | 0.3096 | 0.7312 | 0.0869 |
| GNN / AE | Hetero-GAE | 0.1150 | 0.3650 | 0.5600 | 0.2957 | 0.7465 | 0.0858 |
| GNN / AE | Hetero-GATv2Conv | 0.1450 | 0.2900 | 0.4950 | 0.2954 | 0.7133 | 0.1014 |
| Baseline Graf | Popularity (Intra-Prodi) | 0.1600 | **0.4300** | **0.6300** | **0.3447** | 0.7888 | 0.1139 |
| Baseline Graf | Personalized PageRank (PPR) | 0.1550 | 0.4050 | 0.5750 | 0.3423 | **0.7933** | **0.1440** |
| Baseline Graf | Hetero Adamic-Adar | 0.1600 | 0.3150 | 0.3950 | 0.2941 | 0.6682 | 0.1052 |
| Baseline Graf | Meta-Path Common Neighbors | 0.1300 | 0.3100 | 0.3950 | 0.2799 | 0.6647 | 0.0822 |

*(Catatan: Pada evaluasi pendamping `dibimbing_oleh_p2`, kepatuhan filter `P2 != P1` mencapai `100%` di seluruh model, dengan `ROC-AUC P2` Testing tertinggi oleh `Hetero-GATv2Conv = 0.6518` dan `Hetero-SAGEConv = 0.6430`.)*

---

## Struktur Repositori

```text
├── notebooks/
│   ├── 01_scraping_digilib_ojs.ipynb          # Scraping dua tahap Digilib UNESA (FT) & artikel OJS
│   ├── 02_eda_dan_preprocessing.ipynb         # Pembersihan data, masking leakage, fallback kata kunci, bukti Before-After
│   ├── 03_ena_dan_konstruksi_graf.ipynb       # ENA lengkap & konstruksi HeteroData non-NLP bebas leakage
│   ├── 04_modeling_gnn_dan_autoencoder.ipynb  # Training Hetero-GAE/VGAE, SAGEConv, GATv2Conv & Hyperparameter Tuning
│   └── 05_baseline_dan_evaluasi.ipynb         # 4 Baseline graf klasik, evaluasi terpadu 9 model, & studi kasus Top-5
├── data/
│   ├── raw_skripsi_ft_unesa.csv               # Dataset mentah hasil scraping FT UNESA (3.680 baris)
│   ├── clean_skripsi_infokom_unesa.csv        # Dataset bersih rumpun Infokom TI & SI (771 baris, 0 kosong)
│   ├── graph_infokom_heterodata.pt            # Objek graf PyTorch Geometric (HeteroData) siap latih
│   └── node_mappings.json                     # Pemetaan ID 4 simpul, roster prodi, & metadata fitur
├── output/
│   ├── 01_kelengkapan_kolom.png .. 08_analisis_warm_vs_cold_start.png
│   ├── ena_01_degree_distribution.png .. ena_03_subgraf_heterogen.png
│   ├── 04_ilustrasi_arsitektur_gnn.png, 04_training_curves_gnn.png, 04_perbandingan_model_gnn.png
│   ├── predictions/                           # 18 file prediksi JSON standar (9 model x 2 split)
│   └── *.csv                                  # Tabel ringkasan ENA, bukti Before-After, tuning, & benchmark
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

1. *Thesis Supervisor Recommendation with Representative Content and Information Retrieval*. DOI: https://doi.org/10.20473/jisebi.6.2.143-150
2. *A dynamic heterogeneous graph neural network for interpretable inventor collaboration prediction*. DOI: https://doi.org/10.1007/s44443-025-00255-4
3. *RevGNN: Negative Sampling Enhanced Contrastive Graph Learning for Academic Reviewer Recommendation*. DOI: https://doi.org/10.1145/3679200
4. *Identifying scientific collaboration opportunities based on heterogeneous hypergraph link prediction*. DOI: https://doi.org/10.1007/s44443-026-00474-3
5. *MECCH: Metapath Context Convolution-based Heterogeneous Graph Neural Networks*. ScienceDirect: https://www.sciencedirect.com/science/article/abs/pii/S0893608023006548?via%3Dihub
6. *A Comprehensive Survey of Graph Neural Networks for Knowledge Graph*. DOI: https://doi.org/10.1109/ACCESS.2022.3191784
