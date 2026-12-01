# Prediksi Hubungan Pembimbing–Karya Tulis Akhir pada Knowledge Graph Repositori Skripsi FMIPA UNESA Menggunakan Heterogeneous Graph Neural Network

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Graf Sains Data** — S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

**Kelas:** `2023 D` (Kelompok 4)  
**Tim Pengembang:**
- **Ketua:** Moch. Faiz Febriawan (`23031554068`)
- **Anggota 1:** M. Raihan Firdaus (`23031554164`)
- **Anggota 2:** Lofian Rafi Qurotul Ain (`23031554221`)
- **Anggota 3:** Muhammad Abdillah Caesar (`23031554245`)

---

## Deskripsi Proyek

Penentuan dosen pembimbing skripsi di perguruan tinggi kerap masih bergantung pada preferensi subjektif atau kuota administratif, sedangkan pencocokan kata kunci konvensional mengabaikan relasi akademik antar-dosen dan lintas topik. Proyek ini memodelkan metadata skripsi FMIPA UNESA menjadi **Heterogeneous Knowledge Graph** untuk memprediksi kesesuaian hubungan antara karya tulis akhir dan dosen pembimbing menggunakan **Heterogeneous Graph Neural Network (GNN)** pada skema **Inductive Link Prediction** berbasis waktu (*temporal split*).

### Tujuan Utama
1. Mengakuisisi dan menyusun dataset metadata skripsi FMIPA UNESA melalui *web scraping* dua tahap dari Digilib UNESA (`digilib.unesa.ac.id`) dan halaman artikel OJS terkait, disertai pembersihan teks, *entity matching* nama dosen (`RapidFuzz`), dan anonimisasi identitas mahasiswa.
2. Memodelkan data menjadi *Knowledge Graph* heterogen (4 jenis simpul, 5 jenis busur).
3. Merancang dan melatih *Heterogeneous GNN* (mengacu *GNN Design Space*) dengan pembagian kronologis bebas *data leakage* (latih `2020–2024`, validasi `2025`, uji `2026`) dan *negative sampling* intra-prodi.
4. Mengevaluasi rekomendasi Top-K dosen pembimbing menggunakan metrik `Hits@K`, `MRR`, `ROC-AUC`, dan `Average Precision (AP)`.

---

## Ringkasan Dataset & Graf Awal (FMIPA UNESA)

- **Sumber:** Scraping dua tahap `digilib.unesa.ac.id/advsearch` (Skripsi FMIPA) + tautan artikel OJS (`ejournal.unesa.ac.id` & portal terkait).
- **Jumlah data valid:** `309` skripsi lintas `11` program studi FMIPA UNESA (rentang tahun `2020–2026`).
- **Jumlah dosen unik:** `191` dosen (hasil normalisasi & *fuzzy entity matching* dari `195` nama awal).
- **Ontologi Knowledge Graph:**
  - **4 Jenis Simpul:** `Karya` (132 fitur), `Dosen` (132 fitur), `Kata Kunci / Keyword` (129 fitur), `Program Studi` (64 fitur).
  - **5 Jenis Busur:** `has_keyword`, `belongs_to`, `member_of`, `co_supervised`, dan target `supervised_by`.
- **Statistik Graf Awal:** `1.490` simpul, `2.327` busur, *sparsity* global `99,32%`, *sparsity* intra-prodi `94,22%`, `1` *connected component*.

## Rencana Arsitektur GNN (*GNN Design Space*)

- **Pra-proses:** Proyeksi `Linear(in_dim → 64) + LayerNorm(64) + ReLU` untuk tiap jenis simpul.
- **MESSAGE & Lapisan GNN:** `2× HeteroConv` (`SAGEConv` sebagai *baseline*, dibandingkan dengan `GATv2Conv`), dilengkapi `Linear(64 → 64) + LayerNorm(64) + ReLU + Dropout(0.2) + Skip Connection` dan agregasi `mean`.
- **Post-proses (*Edge Decoder*):** Gabungan `[z_karya || z_dosen || (z_karya ⊙ z_dosen)]` (`in_dim = 192`) → `MLP(192 → 64 → 1)` + `Sigmoid`.

---

## Struktur Repositori

```text
├── code/
│   └── scraping_data.ipynb              # Scraping Digilib UNESA & artikel OJS
├── data/
│   ├── harvest_unesa_web_ojs - harvest_unesa_web_ojs.csv  # Data hasil scraping (N = 309)
│   └── cleaned_unesa.csv                # Data bersih hasil preprocessing & entity matching
├── output/
│   ├── unesa_kelengkapan_kolom.png      # Kelengkapan 26 kolom dataset
│   ├── unesa_sebaran_tahun.png          # Distribusi tahun & rencana temporal split
│   ├── unesa_prodi_keyword.png          # Sebaran 11 prodi FMIPA & sumber kata kunci
│   ├── unesa_bimbingan_abstrak.png      # Distribusi bimbingan dosen & panjang abstrak
│   └── unesa_subgraf_sampel.png         # Visualisasi subgraf Knowledge Graph
├── EDA.ipynb                            # Preprocessing, entity matching, & EDA
├── requirements.txt                     # Daftar dependensi Python
└── README.md
```

## Cara Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Referensi

1. *Thesis Supervisor Recommendation with Representative Content and Information Retrieval*. DOI: https://doi.org/10.20473/jisebi.6.2.143-150
2. *A dynamic heterogeneous graph neural network for interpretable inventor collaboration prediction*. DOI: https://doi.org/10.1007/s44443-025-00255-4
3. *RevGNN: Negative Sampling Enhanced Contrastive Graph Learning for Academic Reviewer Recommendation*. DOI: https://doi.org/10.1145/3679200
4. *Identifying scientific collaboration opportunities based on heterogeneous hypergraph link prediction*. DOI: https://doi.org/10.1007/s44443-026-00474-3
5. *MECCH: Metapath Context Convolution-based Heterogeneous Graph Neural Networks*. ScienceDirect: https://www.sciencedirect.com/science/article/abs/pii/S0893608023006548?via%3Dihub
6. *A Comprehensive Survey of Graph Neural Networks for Knowledge Graph*. DOI: https://doi.org/10.1109/ACCESS.2022.3191784
