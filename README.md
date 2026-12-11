# 🩺 Klasifikasi Diagnosis Kanker Payudara dengan K-Nearest Neighbors (KNN)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ta10-knn-breast-cancer-foh7pn7fpijk6nb6xcjgd2.streamlit.app)

Tugas Akhir 10 (TA-10) mata praktikum **Pembelajaran Mesin**, Program Studi Teknik Informatika, Universitas Bale Bandung.

Proyek ini menerapkan algoritma **K-Nearest Neighbors (KNN)** untuk mengklasifikasikan tumor payudara menjadi **jinak (Benign)** atau **ganas (Malignant)** dari 30 fitur hasil pengukuran citra sel. Mulai dari preprocessing, pencarian nilai K optimal, evaluasi model, sampai aplikasi web yang sudah di-deploy.

🔗 **Demo aplikasi:** https://ta10-knn-breast-cancer-foh7pn7fpijk6nb6xcjgd2.streamlit.app

> ⚠️ **Disclaimer:** proyek ini dibuat untuk tujuan pembelajaran. Aplikasi **bukan alat diagnosis medis** dan tidak boleh dipakai untuk mengambil keputusan klinis.

![Tampilan aplikasi](images/app_jinak.png)

---

## 📑 Daftar Isi

1. [Fitur](#-fitur)
2. [Dataset](#-dataset)
3. [Metodologi](#-metodologi)
4. [Hasil](#-hasil)
5. [Struktur Repositori](#-struktur-repositori)
6. [Cara Menjalankan](#-cara-menjalankan)
7. [Cara Menggunakan Aplikasi](#-cara-menggunakan-aplikasi)
8. [Deployment](#-deployment)
9. [Teknologi](#-teknologi)
10. [Keterbatasan](#-keterbatasan)
11. [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)
12. [Pemecahan Masalah](#-pemecahan-masalah)
13. [Referensi](#-referensi)
14. [Penulis](#-penulis)

---

## ✨ Fitur

- Alur lengkap di notebook: **Load Data → Split → Scale → Cari K Optimal → Evaluasi → Prediksi Data Baru**.
- Standardisasi fitur dengan `StandardScaler` yang **di-fit hanya pada data latih** (tanpa data leakage).
- Eksperimen **K = 1 sampai 40** dengan grafik error rate, ditambah pengecekan **5-fold cross validation**.
- Evaluasi dengan confusion matrix, accuracy, precision, recall, dan F1-score.
- Aplikasi web **Streamlit** dengan 30 input fitur, tombol contoh data, hasil prediksi, peluang, dan tabel 7 tetangga terdekat.

## 📊 Dataset

| Item          | Keterangan                                                                                                                                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Nama          | Breast Cancer Wisconsin (Diagnostic)                                                                                                                    |
| Sumber        | [Kaggle (UCI Machine Learning)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) / [UCI Repository](https://doi.org/10.24432/C5DW2B) |
| Jumlah sampel | 569                                                                                                                                                     |
| Jumlah fitur  | 30 fitur numerik                                                                                                                                        |
| Target        | `diagnosis`: **B** = Benign/jinak (357), **M** = Malignant/ganas (212)                                                                                  |
| Nilai hilang  | Tidak ada (kolom kosong `Unnamed: 32` dibuang)                                                                                                          |

Fitur dihitung dari citra _fine needle aspirate_ (FNA) massa payudara. Ada 10 karakteristik inti sel: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, `fractal_dimension`. Masing-masing dalam tiga bentuk: **mean**, **standard error (se)**, dan **worst**, sehingga totalnya 30 fitur.

![Distribusi kelas](images/distribusi_kelas.png)

## 🔬 Metodologi

1. **Load & bersihkan data**: kolom `id` dan `Unnamed: 32` dibuang, target di-encode (B = 0, M = 1).
2. **Train-test split**: 80% latih (455 sampel) dan 20% uji (114 sampel), `stratify=y`, `random_state=42`.
3. **Feature scaling**: `StandardScaler` di-fit pada data latih, lalu dipakai untuk men-transform data uji. Ini penting karena KNN memakai jarak Euclidean dan fitur seperti `area_mean` (simpangan baku sekitar 360) akan mendominasi fitur seperti `smoothness_mean` (sekitar 0,014).
4. **Mencari K optimal**: model dilatih untuk K = 1 sampai 40, error rate dihitung pada data uji. Pengecekan tambahan memakai 5-fold stratified cross validation dengan `Pipeline` (scaler di-fit per fold).
5. **Model final**: KNN dengan **K = 7**, jarak Euclidean, voting mayoritas.
6. **Evaluasi**: confusion matrix dan classification report pada data uji.
7. **Simulasi data baru**: dua pasien dummy diprediksi menggunakan model dan scaler yang sama.
8. **Deployment**: model, scaler, dan data pendukung disimpan dengan `joblib` (`model_knn.joblib`), lalu dipakai oleh aplikasi Streamlit.

## 📈 Hasil

### Pemilihan nilai K

![Error rate vs K](images/error_rate_vs_k.png)

- Error rate terendah **4,39%** dicapai pada **K = 5** dan **K = 7**.
- **K = 7** dipilih karena ganjil (menghindari seri) dan kurvanya lebih stabil dibanding K = 5.
- K sangat kecil cenderung _overfitting_ (error K = 2 sebesar 8,77%), sedangkan K besar mendatar di sekitar 5,26% mulai K = 24 (mengarah ke _underfitting_).

![Test vs CV](images/test_vs_cv.png)

Cross validation menunjuk K = 3 sebagai yang terbaik (error 2,64%), tetapi K = 7 tetap berada di zona error rendah (3,08%).

|     K | Error uji (%) | Error CV (%) |
| ----: | ------------: | -----------: |
|     1 |          7,02 |         4,40 |
|     3 |          6,14 |         2,64 |
|     5 |          4,39 |         3,52 |
| **7** |      **4,39** |     **3,08** |
|     9 |          5,26 |         3,52 |
|    15 |          5,26 |         3,96 |
|    25 |          5,26 |         4,62 |
|    40 |          5,26 |         4,84 |

### Evaluasi model final (K = 7)

**Akurasi: 95,61%** (109 dari 114 sampel uji benar).

![Confusion matrix](images/confusion_matrix.png)

| Kelas        | Precision | Recall | F1-score | Support |
| ------------ | --------: | -----: | -------: | ------: |
| Jinak (B)    |      0,95 |   0,99 |     0,97 |      72 |
| Ganas (M)    |      0,97 |   0,90 |     0,94 |      42 |
| **Accuracy** |           |        | **0,96** |     114 |
| Macro avg    |      0,96 |   0,95 |     0,95 |     114 |
| Weighted avg |      0,96 |   0,96 |     0,96 |     114 |

- Confusion matrix: TN = 71, FP = 1, FN = 4, TP = 38.
- Model tidak bias parah ke satu kelas, tetapi sedikit condong ke kelas jinak (recall 0,99 vs 0,90).
- Dalam konteks medis, _false negative_ (kasus ganas terlewat) adalah kesalahan paling berbahaya, jadi recall kelas ganas adalah metrik yang perlu ditingkatkan.

> Catatan: data uji hanya 114 sampel, sehingga selisih satu sampel setara sekitar 0,88%. Perbedaan K = 5 dan K = 7 tidak signifikan secara statistik.

## 📁 Struktur Repositori

```
ta10-knn-breast-cancer/
├── TA10_KNN_Breast_Cancer.ipynb   # Notebook: Load → Split → Scale → Cari K → Evaluasi → Prediksi Baru
├── app.py                         # Aplikasi web Streamlit
├── model_knn.joblib               # Model KNN (K=7) + scaler + data pendukung (dibuat oleh notebook)
├── data.csv                       # Dataset Breast Cancer Wisconsin (Diagnostic)
├── requirements.txt               # Daftar dependensi
├── images/                        # Gambar untuk README
└── README.md
```

## 🚀 Cara Menjalankan

### Prasyarat

- Python 3.10 atau lebih baru
- Git (opsional, bisa juga download ZIP)

### 1. Clone repositori

```bash
git clone https://github.com/sonimochleviansyah/ta10-knn-breast-cancer.git
cd ta10-knn-breast-cancer
```

### 2. (Disarankan) Buat virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Pasang dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan notebook

```bash
pip install notebook
jupyter notebook TA10_KNN_Breast_Cancer.ipynb
```

Pilih **Run All**. Notebook akan menampilkan semua grafik dan evaluasi, lalu menyimpan ulang `model_knn.joblib`. Notebook juga bisa dijalankan di Google Colab: upload `data.csv` dan notebook-nya, lalu Run All.

### 5. Jalankan aplikasi web

```bash
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

## 🖱️ Cara Menggunakan Aplikasi

1. Buka aplikasi (lokal atau [versi online](https://ta10-knn-breast-cancer-foh7pn7fpijk6nb6xcjgd2.streamlit.app)).
2. Klik salah satu tombol contoh: **median kasus JINAK**, **median kasus GANAS**, atau **Reset** (median seluruh data). Atau isi manual ke-30 fitur pada tab _mean_, _se_, dan _worst_.
3. Klik **Prediksi**.
4. Aplikasi menampilkan hasil (JINAK atau GANAS), peluang, dan tabel **7 tetangga terdekat** beserta jarak dan labelnya.

> Peluang pada KNN adalah proporsi tetangga yang berlabel sama. Nilai 100% berarti ketujuh tetangga terdekat berlabel sama.

![Hasil prediksi kasus ganas](images/app_ganas.png)

## ☁️ Deployment

Aplikasi di-deploy di **Streamlit Community Cloud**:

1. Push semua file ke repositori GitHub (publik).
2. Buka [share.streamlit.io](https://share.streamlit.io), login dengan GitHub, lalu pilih **Create app**.
3. Pilih repositori dan branch `main`, isi **Main file path** dengan `app.py`, lalu **Deploy**.

## 🛠️ Teknologi

- **Python**: pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning**: scikit-learn (`KNeighborsClassifier`, `StandardScaler`, `train_test_split`, `cross_val_score`, `classification_report`, `confusion_matrix`)
- **Aplikasi web**: Streamlit
- **Penyimpanan model**: joblib

## ⚠️ Keterbatasan

- Data uji kecil (114 sampel), sehingga estimasi performa punya ketidakpastian.
- Pemilihan K memakai data uji sesuai instruksi tugas, sehingga ada risiko sedikit optimistis. Cross validation dipakai sebagai pembanding.
- KNN adalah _lazy learning_: seluruh data latih disimpan dan jarak dihitung ke semua data setiap prediksi, sehingga kurang efisien pada data yang sangat besar.
- Recall kelas ganas 0,90 berarti masih ada kasus ganas yang terlewat.
- Aplikasi hanya untuk demonstrasi pembelajaran, bukan untuk diagnosis medis.

## 🔭 Pengembangan Selanjutnya

- Meningkatkan recall kelas ganas (mis. menurunkan ambang keputusan atau pembobotan tetangga berdasarkan jarak, `weights='distance'`).
- Mencoba metrik jarak lain (Manhattan, Minkowski).
- Memilih K dengan cross validation berulang dan `GridSearchCV`.
- Membandingkan dengan algoritma lain (SVM, Random Forest, ANN).

## 🧯 Pemecahan Masalah

| Masalah                                                                        | Solusi                                                                                                                    |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError`                                                          | Jalankan `pip install -r requirements.txt` dan pastikan `requirements.txt` ada di folder utama repo.                      |
| Peringatan atau error saat memuat `model_knn.joblib` (beda versi scikit-learn) | Jalankan ulang notebook (Run All) agar `model_knn.joblib` dibuat ulang dengan versi scikit-learn di komputermu.           |
| `FileNotFoundError: data.csv`                                                  | Pastikan `data.csv` berada di folder yang sama dengan notebook dan `app.py`.                                              |
| Aplikasi online lambat dibuka                                                  | Streamlit Cloud menidurkan aplikasi yang lama tidak dipakai. Klik tombol untuk membangunkannya dan tunggu beberapa detik. |

## 📚 Referensi

- Cover, T., and Hart, P. (1967). Nearest Neighbor Pattern Classification. _IEEE Transactions on Information Theory_, 13(1), 21–27.
- Halder, R. K., Uddin, M. N., Uddin, A., and Aryal, S. (2024). Enhancing K-nearest neighbor algorithm: a comprehensive review and performance analysis of modifications. _Journal of Big Data_. https://doi.org/10.1186/s40537-024-00973-y
- Kataria, A., and Singh, M. D. (2013). A Review of Data Classification Using K-Nearest Neighbour Algorithm. _International Journal of Emerging Technology and Advanced Engineering_, 3(6), 354–360.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. _Journal of Machine Learning Research_, 12, 2825–2830.
- Wolberg, W., Mangasarian, O., Street, N., and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

## 👤 Penulis

**Soni Moch leviansyah** NIM 301240030
Program Studi Teknik Informatika, Universitas Bale Bandung
Dosen Pengampu: Mohammad Bayu Anggara, S.Kom., M.Kom.

---

Dataset digunakan sesuai ketentuan UCI Machine Learning Repository dan Kaggle. Proyek ini dibuat untuk keperluan akademik.
