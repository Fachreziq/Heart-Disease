import joblib, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

st.set_page_config(page_title="KNN Risiko Penyakit Jantung", page_icon="❤️", layout="wide")
art = joblib.load("knn_heart.joblib")
knn, scaler, cols, num_cols, K = art["model"], art["scaler"], art["columns"], art["num_cols"], art["k"]

st.title("❤️ Skrining Risiko Penyakit Jantung (KNN)")
st.caption(f"Fadhly Muhammad Fachrezi | 301240001 | KNN (K={K}, Euclidean) | Dataset UCI Heart Disease (Cleveland)")

@st.cache_data
def load_eval():
    df = pd.read_csv("data/heart.csv", encoding="utf-8-sig")
    df["target"] = 1 - df["target"]
    X = pd.get_dummies(df[num_cols + ["sex", "cp", "exang"]], columns=["cp"], prefix="cp", dtype=int)
    y = df["target"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler()
    Xtr_s, Xte_s = Xtr.copy(), Xte.copy()
    Xtr_s[num_cols] = sc.fit_transform(Xtr[num_cols]); Xte_s[num_cols] = sc.transform(Xte[num_cols])
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    for k in range(1, 41):
        m = KNeighborsClassifier(n_neighbors=k).fit(Xtr_s, ytr)
        rows.append((k, np.mean(m.predict(Xte_s) != yte),
                     1 - cross_val_score(KNeighborsClassifier(n_neighbors=k), Xtr_s, ytr, cv=skf).mean()))
    elbow = pd.DataFrame(rows, columns=["K", "Error rate (data test)", "Error rate (CV 5-fold)"]).set_index("K")
    pred = KNeighborsClassifier(n_neighbors=K).fit(Xtr_s, ytr).predict(Xte_s)
    rep = pd.DataFrame(classification_report(yte, pred, target_names=["Tidak ada (0)", "Ada (1)"], output_dict=True)).T.round(3)
    return df, elbow, confusion_matrix(yte, pred), rep

df, elbow, cm, rep = load_eval()
tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 Evaluasi Model", "🗂️ Data"])

with tab1:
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
        pred = knn.predict(d)[0]; proba = knn.predict_proba(d)[0, 1]
        if pred == 1:
            st.error(f"Pasien diprediksi: **ADA penyakit jantung (berisiko)** — probabilitas {proba:.0%}")
        else:
            st.success(f"Pasien diprediksi: **TIDAK ada penyakit jantung** — probabilitas penyakit {proba:.0%}")

        g1, g2 = st.columns(2)
        votes = pd.Series({"Tidak ada (0)": round((1 - proba) * K), "Ada (1)": round(proba * K)})
        g1.subheader(f"Voting {K} tetangga terdekat")
        g1.bar_chart(votes)
        g2.subheader("Posisi pasien vs rata-rata kelas")
        mean_cls = df.groupby("target")[num_cols].mean().T
        mean_cls.columns = ["Rata-rata tidak ada", "Rata-rata ada"]
        mean_cls["Pasien ini"] = [age, trestbps, chol, thalach, oldpeak]
        z = (mean_cls.sub(df[num_cols].mean().values, axis=0)).div(df[num_cols].std().values, axis=0)
        g2.bar_chart(z)
        g2.caption("Nilai dalam skor standar (z-score): 0 = rata-rata seluruh data.")

with tab2:
    st.subheader("Metrik model final")
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("K optimal", K); m2.metric("Accuracy (test)", f"{acc:.2f}")
    m3.metric("Recall kelas 'Ada'", f"{rep.loc['Ada (1)', 'recall']:.2f}")
    m4.metric("Precision kelas 'Ada'", f"{rep.loc['Ada (1)', 'precision']:.2f}")
    e1, e2 = st.columns(2)
    e1.subheader("Elbow: Error Rate vs Nilai K")
    e1.line_chart(elbow)
    e2.subheader(f"Confusion Matrix (K={K})")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ConfusionMatrixDisplay(cm, display_labels=["Tidak ada", "Ada"]).plot(ax=ax, cmap="Blues", colorbar=False)
    e2.pyplot(fig)
    st.subheader("Classification report")
    st.dataframe(rep, width='stretch')

with tab3:
    st.subheader("Dataset UCI Heart Disease (Cleveland)")
    st.write(f"{df.shape[0]} pasien, {df.shape[1] - 1} fitur. Target: 1 = ada penyakit jantung, 0 = tidak ada.")
    d1, d2 = st.columns(2)
    d1.subheader("Distribusi kelas")
    d1.bar_chart(df["target"].map({0: "Tidak ada (0)", 1: "Ada (1)"}).value_counts())
    d2.subheader("Rata-rata fitur numerik per kelas")
    d2.dataframe(df.groupby("target")[num_cols].mean().round(1).rename(index={0: "Tidak ada", 1: "Ada"}))
    st.dataframe(df.head(30), width='stretch')

st.warning("Alat bantu skrining untuk tugas kuliah, bukan pengganti diagnosis dokter.")
