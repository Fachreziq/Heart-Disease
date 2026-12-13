import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="KNN Risiko Penyakit Jantung", page_icon="❤️")
art = joblib.load("knn_heart.joblib")
knn, scaler, cols, num_cols = art["model"], art["scaler"], art["columns"], art["num_cols"]

st.title("❤️ Skrining Risiko Penyakit Jantung (KNN)")
st.caption(f"Fadhly Muhammad Fachrezi | 301240001 | Model: K-Nearest Neighbors (K={art['k']}, Euclidean) | Dataset UCI Heart Disease (Cleveland)")

c1, c2 = st.columns(2)
age = c1.number_input("Usia (tahun)", 20, 90, 55)
sex = c1.selectbox("Jenis kelamin", [1, 0], format_func=lambda v: "Laki-laki" if v else "Perempuan")
cp = c1.selectbox("Jenis nyeri dada (kode dataset)", [0, 1, 2, 3],
                  format_func=lambda v: {0: "0 - Asimtomatik", 1: "1 - Angina atipikal",
                                         2: "2 - Nyeri non-angina", 3: "3 - Angina tipikal"}[v])
exang = c1.selectbox("Angina akibat olahraga", [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
trestbps = c2.number_input("Tekanan darah istirahat (mmHg)", 80, 220, 130)
chol = c2.number_input("Kolesterol serum (mg/dl)", 100, 600, 240)
thalach = c2.number_input("Detak jantung maksimal", 60, 220, 150)
oldpeak = c2.number_input("Oldpeak (ST depression)", 0.0, 7.0, 1.0, step=0.1)

if st.button("Prediksi", type="primary"):
    row = {"age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach, "oldpeak": oldpeak,
           "sex": sex, "exang": exang}
    for c in range(4):
        row[f"cp_{c}"] = int(cp == c)
    d = pd.DataFrame([row])[cols]
    d[num_cols] = scaler.transform(d[num_cols])
    pred = knn.predict(d)[0]
    proba = knn.predict_proba(d)[0, 1]
    if pred == 1:
        st.error(f"Pasien diprediksi: **ADA penyakit jantung (berisiko)** — probabilitas {proba:.0%}")
    else:
        st.success(f"Pasien diprediksi: **TIDAK ada penyakit jantung** — probabilitas penyakit {proba:.0%}")
    st.caption(f"Berdasarkan voting {art['k']} tetangga terdekat.")

st.warning("Alat bantu skrining untuk tugas kuliah, bukan pengganti diagnosis dokter.")
