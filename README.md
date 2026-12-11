# TA-10: KNN untuk Klasifikasi Kanker Payudara

Dataset: Breast Cancer Wisconsin (Diagnostic), Kaggle/UCI
https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

## Isi
- `TA10_KNN_Breast_Cancer.ipynb` : Load Data → Split → Scale → Cari K Optimal → Evaluasi → Prediksi Baru
- `app.py` : aplikasi Streamlit
- `model_knn.joblib` : model KNN (K=7) + scaler, dihasilkan oleh notebook
- `data.csv`, `requirements.txt`

## Menjalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Upload semua file di atas ke repositori GitHub.
2. Buka https://share.streamlit.io, login dengan GitHub, pilih "Create app".
3. Pilih repositori, branch, dan isi Main file path dengan `app.py`, lalu Deploy.

## Hasil singkat
K optimal = 7, akurasi test = 95,6% (split 80:20, stratified, StandardScaler di-fit hanya pada data train).
