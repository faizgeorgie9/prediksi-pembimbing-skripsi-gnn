# Prediksi Hubungan Dosen Pembimbing dan Skripsi pada Knowledge Graph FMIPA UNESA Menggunakan Heterogeneous GNN

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Graf Sains Data** — S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

## Deskripsi Singkat

Proyek ini memodelkan metadata skripsi FMIPA UNESA menjadi **Heterogeneous Knowledge Graph** untuk memprediksi kesesuaian hubungan antara karya tulis akhir (skripsi) dan dosen pembimbing menggunakan **Heterogeneous Graph Neural Network (GNN)** (*Inductive Link Prediction*).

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

## Ringkasan Dataset Awal (FMIPA UNESA)

- **Jumlah data valid:** 309 skripsi (11 program studi di FMIPA UNESA, tahun 2020–2026)
- **Jumlah dosen unik:** 191 dosen (setelah normalisasi & *fuzzy entity matching* `RapidFuzz`)
- **Struktur graf awal:** 1.490 simpul (`Karya=309`, `Dosen=191`, `KataKunci=979`, `Prodi=11`) dan 2.327 busur
- **Sparsity:** Global `99,32%` | Intra-Prodi `94,22%`

## Cara Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
