import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kanker Payudara dengan KNN", page_icon="🩺", layout="wide")


@st.cache_resource
def load_artifacts():
    return joblib.load("model_knn.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("data.csv").drop(columns=["id", "Unnamed: 32"])


art = load_artifacts()
model, scaler, fitur = art["model"], art["scaler"], art["fitur"]
df = load_data()
X = df[fitur]

st.title("🩺 Prediksi Diagnosis Kanker Payudara (KNN)")
st.caption(
    f"Dataset Breast Cancer Wisconsin (Diagnostic) · K = {art['k']} · "
    f"akurasi pada data uji = {art['akurasi_test']:.1%}"
)
st.warning(
    "Aplikasi ini hanya untuk tugas kuliah (demonstrasi KNN), bukan alat diagnosis medis.",
    icon="⚠️",
)

# ---- Preset contoh data ----
def set_preset(nilai: dict):
    for f in fitur:
        st.session_state[f] = float(nilai[f])


c1, c2, c3 = st.columns(3)
if c1.button("Isi contoh: median kasus JINAK", width="stretch"):
    set_preset(art["median_jinak"])
if c2.button("Isi contoh: median kasus GANAS", width="stretch"):
    set_preset(art["median_ganas"])
if c3.button("Reset (median seluruh data)", width="stretch"):
    set_preset(X.median())

for f in fitur:
    if f not in st.session_state:
        st.session_state[f] = float(X[f].median())

# ---- Input fitur, dikelompokkan ----
tabs = st.tabs(["Fitur rata-rata (mean)", "Fitur galat baku (se)", "Fitur terburuk (worst)"])
for tab, akhiran in zip(tabs, ["_mean", "_se", "_worst"]):
    with tab:
        kolom = [f for f in fitur if f.endswith(akhiran)]
        grid = st.columns(3)
        for i, f in enumerate(kolom):
            lo, hi = float(X[f].min()), float(X[f].max())
            grid[i % 3].number_input(
                f, min_value=lo * 0.5, max_value=hi * 1.5, step=(hi - lo) / 200, format="%.4f", key=f
            )

# ---- Prediksi ----
if st.button("Prediksi", type="primary", width="stretch"):
    baris = pd.DataFrame([[st.session_state[f] for f in fitur]], columns=fitur)
    baris_s = scaler.transform(baris)
    pred = int(model.predict(baris_s)[0])
    peluang = model.predict_proba(baris_s)[0]

    if pred == 1:
        st.error(f"Pasien diprediksi: **GANAS (Malignant)** · peluang ganas {peluang[1]:.0%}")
    else:
        st.success(f"Pasien diprediksi: **JINAK (Benign)** · peluang jinak {peluang[0]:.0%}")

    jarak, idx = model.kneighbors(baris_s)
    tetangga = pd.DataFrame(
        {
            "Tetangga ke-": range(1, len(idx[0]) + 1),
            "Jarak": jarak[0].round(3),
            "Diagnosis (data latih)": ["Ganas (M)" if art['y_train'][i] == 1 else "Jinak (B)" for i in idx[0]],
        }
    )
    st.subheader(f"{art['k']} tetangga terdekat")
    st.dataframe(tetangga, hide_index=True, width="stretch")
