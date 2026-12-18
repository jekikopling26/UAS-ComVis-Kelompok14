# Klasifikasi Motif Batik Indonesia dengan Peta Fitur SIFT dan LBP menggunakan CNN dan MobileNetV2

Tugas Ujian Akhir Semester (UAS) mata kuliah **Computer Vision**
Program Studi Sarjana Sistem Informasi, Fakultas Sains dan Teknologi, Universitas Airlangga (2026)

## Anggota Kelompok 14

| Nama | NIM |
|---|---|
| Oksaviyana Alfarezi | 187221097 |
| Dzaky Muttaqi Sunaryadi | 187231075 |
| Raditya Nauval Ramadhan | 187231077 |
| Dimas Akbar Hataputra | 187231088 |
| Amir Gymnastiar | 187231093 |

## Ringkasan

Proyek ini mengolah citra motif batik dalam tiga bagian:

1. **Bagian A – Enhancement dan evaluasi.** Citra diubah ukurannya menjadi 256 × 256 dan dikonversi ke grayscale. Setelah itu citra diproses dengan HE, Contrast Stretching, dan CLAHE, masing-masing dalam tiga versi: tanpa filter, dengan median filter 3 × 3, dan dengan Gaussian filter 3 × 3, sehingga ada 9 varian. Setiap varian dievaluasi dengan MSE dan PSNR, lalu varian terbaik dipilih secara otomatis.
2. **Bagian B – Ekstraksi fitur.** Dari varian terbaik dibuat dua peta fitur berukuran 3 × 128 × 128:
   - **Metode 1: SIFT** – dense SIFT (grid 32 × 32) dan RootSIFT, lalu diringkas dengan PCA menjadi 3 komponen
   - **Metode 2: LBP** – LBP uniform pada 3 skala, yaitu (P, R) = (8, 1), (16, 2), (24, 3)
3. **Bagian C – Klasifikasi deep learning.** Setiap peta fitur dilatih dengan **CNN** (dari nol) dan **MobileNetV2** (pretrained ImageNet, fine-tuning), sehingga ada 4 output. Evaluasi dilakukan dengan split 80:20 dan stratified 5-fold cross-validation.

## Dataset

Dataset yang digunakan adalah [Indonesian Batik Motifs (Kaggle)](https://www.kaggle.com/datasets/dionisiusdh/indonesian-batik-motifs), yang berisi 983 citra dalam 20 kelas motif batik.

**Penelitian ini hanya menggunakan 5 dari 20 kelas**, dengan total 239 citra:

| Kelas | Folder | Jumlah citra | Ciri visual |
|---|---|---|---|
| Ceplok | `batik-ceplok` | 48 | Motif geometris (lingkaran, bintang, bunga) yang tersusun berulang |
| Kawung | `batik-kawung` | 45 | Susunan elips yang berulang secara teratur |
| Megamendung | `batik-megamendung` | 46 | Garis lengkung menyerupai awan yang berlapis |
| Parang | `batik-parang` | 50 | Pola miring (diagonal) yang berulang |
| Tambal | `batik-tambal` | 50 | Bidang-bidang yang masing-masing berisi motif berbeda |
| **Total** | | **239** | |

Kelima kelas ini dipilih karena memiliki karakter visual yang beragam (geometris, lengkung, diagonal, dan campuran), sekaligus agar waktu komputasi tetap wajar di CPU. **Lima belas kelas lainnya tidak digunakan**, sehingga hasil penelitian ini belum mewakili seluruh 20 kelas.

Catatan: berkas `batik-megamendung/49.jpg` bukan citra yang valid sehingga dilewati oleh program.

Data dibagi 80:20 secara berstrata (191 citra latih dan 48 citra uji), dan juga dievaluasi dengan stratified 5-fold cross-validation.

Dataset **tidak disertakan** di repositori ini. Unduh dari Kaggle, lalu letakkan foldernya sejajar dengan notebook:

```
├── UAS_ComVis_Batik.ipynb
├── requirements.txt
└── Dataset Indonesian Batik Motifs/
    ├── batik-ceplok/
    ├── batik-kawung/
    ├── batik-megamendung/
    ├── batik-parang/
    └── batik-tambal/
```

Folder kelas lain dari dataset boleh tetap ada di sana. Program hanya membaca lima folder di atas, sesuai pengaturan `CLASSES` di notebook.

## Hasil Utama

### Bagian A – Rata-rata MSE dan PSNR (239 citra)

| Varian | Rata-rata MSE | Rata-rata PSNR (dB) |
|---|---|---|
| HE | 1.951,29 | 17,00 |
| Contrast Stretching | 613,37 | 24,21 |
| **CLAHE (terpilih)** | **561,38** | **21,90** |
| HE + Median | 2.332,93 | 15,57 |
| Contrast Stretching + Median | 1.136,76 | 19,16 |
| CLAHE + Median | 965,67 | 19,20 |
| HE + Gaussian | 2.078,38 | 16,22 |
| Contrast Stretching + Gaussian | 832,13 | 20,37 |
| CLAHE + Gaussian | 790,79 | 19,82 |

Kelompok **tanpa filter** memberikan hasil terbaik. Median filter dan Gaussian filter menaikkan MSE pada ketiga metode enhancement, karena keduanya menghapus atau mengaburkan detail halus motif batik.

### Bagian C – Hasil Klasifikasi

| Output | Fitur + Model | Akurasi split 80:20 | Akurasi 5-fold CV (rata-rata ± std) |
|---|---|---|---|
| 1 | SIFT + CNN | 0,542 | 0,595 ± 0,082 |
| 2 | SIFT + MobileNetV2 | **0,667** | 0,624 ± 0,037 |
| 3 | LBP + CNN | 0,562 | 0,465 ± 0,071 |
| 4 | LBP + MobileNetV2 | 0,604 | **0,632 ± 0,066** |

MobileNetV2 memberikan hasil tertinggi. Dengan MobileNetV2, peta SIFT dan peta LBP menghasilkan akurasi yang setara.

## Struktur Repositori

| Berkas / Folder | Isi |
|---|---|
| `UAS_ComVis_Batik.ipynb` | Kode lengkap Bagian A, B, dan C |
| `requirements.txt` | Daftar pustaka Python |
| `output/` | Gambar dan CSV hasil: MSE/PSNR, peta fitur, confusion matrix, kurva loss, dan hasil cross-validation |

## Cara Menjalankan

1. Pasang Python 3.10 atau versi yang lebih baru.
2. Pasang pustaka:
   ```bash
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```
3. Buka `UAS_ComVis_Batik.ipynb` di VS Code atau Jupyter, lalu jalankan semua sel (**Run All**).
4. Saat pertama kali dijalankan, komputer harus terhubung ke internet untuk mengunduh bobot MobileNetV2.

Perkiraan waktu di CPU: sekitar 4 menit tanpa cross-validation, ditambah sekitar 16 menit untuk 5-fold CV. Cross-validation bisa dilewati dengan mengubah `RUN_CV = False` di sel konfigurasi.
