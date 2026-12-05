# Prediksi Hubungan Pembimbing–Karya Tulis Akhir pada Knowledge Graph Repositori Skripsi Fakultas Teknik UNESA Menggunakan Heterogeneous Graph Neural Network

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Graf Sains Data** — S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

**Kelas:** `2023 D` (Kelompok 4)  
**Tim Pengembang:**
- **Ketua:** Moch. Faiz Febriawan (`23031554068`)
- **Anggota 1:** M. Raihan Firdaus (`23031554164`)
- **Anggota 2:** Lofian Rafi Qurotul Ain (`23031554221`)
- **Anggota 3:** Muhammad Abdillah Caesar (`23031554245`)

---

## Deskripsi Proyek

Penentuan dosen pembimbing skripsi di perguruan tinggi kerap masih bergantung pada preferensi subjektif atau kuota administratif, sementara pencocokan kata kunci konvensional mengabaikan relasi akademik antar-dosen dan lintas topik. Proyek ini memodelkan metadata skripsi **rumpun Infokom Fakultas Teknik UNESA** (S1 Teknik Informatika dan S1 Sistem Informasi) menjadi **Heterogeneous Knowledge Graph** untuk memprediksi kesesuaian hubungan antara karya tulis akhir dan dosen pembimbing (Pembimbing 1 dan Pembimbing 2) menggunakan **Heterogeneous Graph Neural Network (GNN)** pada skema **Inductive Link Prediction** berbasis waktu (*temporal split*).

### Tujuan Utama
1. Mengakuisisi dan menyusun dataset metadata skripsi Fakultas Teknik UNESA melalui *web scraping* dua tahap dari Digilib UNESA (`digilib.unesa.ac.id`) dan halaman artikel OJS terkait, lalu memfokuskan cakupan pada rumpun Infokom (TI & SI, periode `2021–2026`), disertai pembersihan teks dwibahasa (ID/EN), penghapusan *text leakage*, *fuzzy entity matching* nama dosen (`RapidFuzz`), dan anonimisasi identitas mahasiswa.
2. Memodelkan data menjadi *Knowledge Graph* heterogen dengan **4 jenis simpul** (setiap simpul `Dosen` berdiri sendiri sebagai entitas individu) dan **6 jenis busur** (`memiliki`, `dimiliki_oleh`, `bagian_dari`, `membimbing_bersama`, `dibimbing_oleh_p1`, dan `dibimbing_oleh_p2`).
3. Merancang dan melatih *Heterogeneous GNN* (mengacu *GNN Design Space*) dengan pembagian kronologis bebas *data leakage* (latih `2021–2024`, validasi `2025`, uji `2026`), *negative sampling* intra-prodi, serta *Dual Edge Decoder* untuk rekomendasi Pembimbing 1 & Pembimbing 2 (`P2 ≠ P1`).
4. Mengevaluasi rekomendasi Top-K dosen pembimbing menggunakan metrik `Hits@1`, `Hits@3`, `Hits@5`, `MRR`, `ROC-AUC`, dan `Average Precision (AP)`, dengan evaluasi utama pada `dibimbing_oleh_p1` dan evaluasi pendamping pada `dibimbing_oleh_p2`.

---

## Ringkasan Dataset & Graf Awal (Rumpun Infokom FT UNESA)

- **Sumber:** Scraping dua tahap `digilib.unesa.ac.id/advsearch` (Skripsi Fakultas Teknik UNESA) + tautan artikel OJS (`ejournal.unesa.ac.id` & portal terkait, dengan dukungan *fallback* Crossref DOI API).
- **Dataset mentah:** `3.680` baris × `27` kolom lintas `13` program studi Fakultas Teknik UNESA.
- **Dataset bersih (rumpun Infokom, `2021–2026`):** `771` karya valid (membuang `9` data tahun `2020`):
  - `S1 Sistem Informasi`: `390` karya (`50,6%`)
  - `S1 Teknik Informatika`: `381` karya (`49,4%`)
- **Rencana *Temporal Split*:**
  - **Training (`2021–2024`):** `427` karya (`55,4%`)
  - **Validation (`2025`):** `144` karya (`18,7%`)
  - **Testing (`2026`):** `200` karya (`25,9%`)
- **Pembersihan & Kelengkapan Kunci:**
  - `55` dosen unik (hasil normalisasi & *fuzzy entity matching* `RapidFuzz ≥ 88` dari `59` varian nama awal).
  - `13` karya terdeteksi mengandung nama dosen pada abstrak (*text leakage*) dan telah dibersihkan.
  - Kelengkapan `pembimbing_1`: `771/771` (`100%`), `pembimbing_2`: `15/771` (`1,95%`), `kata_kunci`: `684/771` (`88,72%`).
- **Ontologi Knowledge Graph:**
  - **4 Jenis Simpul:** `Karya` (`132` fitur), `Dosen` (`132` fitur, individu per dosen), `Kata Kunci` (`129` fitur), `Program Studi` (`64` fitur).
  - **6 Jenis Busur:** `memiliki`, `dimiliki_oleh`, `bagian_dari`, `membimbing_bersama`, serta dua busur target terpisah `dibimbing_oleh_p1` dan `dibimbing_oleh_p2`.
- **Statistik Graf Awal:** `3.564` simpul (`771` Karya, `55` Dosen, `2.736` Kata Kunci, `2` Program Studi), `5.905` busur (`dibimbing_oleh = 793`, `membimbing_bersama = 27`, `memiliki = 4.243`), `1` *connected component*, *sparsity* global `98,13%` (`1:52,5`), dan *sparsity* intra-prodi `97,11%` (`1:33,6`).

## Rencana Arsitektur GNN (*GNN Design Space*)

- **Pra-proses:** Proyeksi `Linear(in_dim → 64) + LayerNorm(64) + ReLU` untuk menyamakan ruang laten tiap jenis simpul ke `64` dimensi.
- **MESSAGE & Lapisan GNN:** `2× HeteroConv` (`SAGEConv` sebagai *baseline*, dibandingkan dengan `GATv2Conv`), dilengkapi `Linear(64 → 64) + LayerNorm(64) + ReLU + Dropout(0.2) + Skip Connection (sum)` dan agregasi `mean`.
- **Post-proses (*Dual Edge Decoder*):** Penggabungan `[z_karya || z_dosen || (z_karya ⊙ z_dosen)]` (`in_dim = 192`) → `MLP(192 → 64 → 1)` + `Sigmoid` secara terpisah untuk `dibimbing_oleh_p1` dan `dibimbing_oleh_p2`, dengan penyaringan `P2 ≠ P1` pada tahap inferensi.

---

## Struktur Repositori

```text
├── notebooks/
│   ├── 01_scraping_digilib_ojs.ipynb        # Scraping dua tahap Digilib UNESA (FT) & artikel OJS
│   └── 02_eda_dan_preprocessing.ipynb       # Pembersihan data, entity matching, EDA, & analisis graf
├── data/
│   ├── raw_skripsi_ft_unesa.csv             # Dataset mentah hasil scraping FT UNESA (3.680 baris)
│   └── clean_skripsi_infokom_unesa.csv      # Dataset bersih rumpun Infokom TI & SI (771 baris)
├── output/
│   ├── 01_kelengkapan_kolom.png             # Kelengkapan kolom dataset rumpun Infokom
│   ├── 02_sebaran_tahun_split.png           # Sebaran tahun terbit & rencana temporal split
│   ├── 03_prodi_dan_kata_kunci.png          # Proporsi TI/SI & kelengkapan sumber kata kunci
│   ├── 04_distribusi_bimbingan_abstrak.png  # Top-15 dosen pembimbing & distribusi panjang abstrak
│   └── 05_subgraf_sampel_infokom.png        # Visualisasi sampel Heterogeneous Knowledge Graph
├── requirements.txt                         # Daftar dependensi Python
└── README.md
```

## Cara Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Setelah dependensi terpasang, buka folder `notebooks/` menggunakan Jupyter Lab atau VS Code untuk menjalankan proses scraping (`01_scraping_digilib_ojs.ipynb`) maupun EDA & preprocessing (`02_eda_dan_preprocessing.ipynb`).

---

## Referensi

1. *Thesis Supervisor Recommendation with Representative Content and Information Retrieval*. DOI: https://doi.org/10.20473/jisebi.6.2.143-150
2. *A dynamic heterogeneous graph neural network for interpretable inventor collaboration prediction*. DOI: https://doi.org/10.1007/s44443-025-00255-4
3. *RevGNN: Negative Sampling Enhanced Contrastive Graph Learning for Academic Reviewer Recommendation*. DOI: https://doi.org/10.1145/3679200
4. *Identifying scientific collaboration opportunities based on heterogeneous hypergraph link prediction*. DOI: https://doi.org/10.1007/s44443-026-00474-3
5. *MECCH: Metapath Context Convolution-based Heterogeneous Graph Neural Networks*. ScienceDirect: https://www.sciencedirect.com/science/article/abs/pii/S0893608023006548?via%3Dihub
6. *A Comprehensive Survey of Graph Neural Networks for Knowledge Graph*. DOI: https://doi.org/10.1109/ACCESS.2022.3191784
