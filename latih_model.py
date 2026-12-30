"""
PELATIHAN DAN EVALUASI MODEL DETEKSI JUDUL CLICKBAIT
Data: CLICK-ID, 15.000 judul berita Indonesia berlabel (data sekunder)
Sumber: William, A. & Sari, Y. (2020). CLICK-ID: A novel dataset for Indonesian
        clickbait headlines. Data in Brief, 32, 106231. Lisensi CC BY 4.0.
Cara pakai: python latih_model.py
"""
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

KELAS = ["non-clickbait", "clickbait"]
os.makedirs("output", exist_ok=True)

# ---------------- 1. DATA ----------------
print("===== 1. DATA =====")
df = pd.read_csv("data/dataset_clickbait.csv", encoding="utf-8-sig")
print("Ukuran data:", df.shape, "| data kosong:", int(df.isnull().sum().sum()))
print(df["label"].value_counts().to_string())

# ---------------- 2. PRA-PEMROSESAN ----------------
# Judul kembar dibuang supaya judul yang sama tidak muncul di data latih dan uji.
print("\n===== 2. PRA-PEMROSESAN =====")
kunci = (df["title"].str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip())
bentrok = df.groupby(kunci)["label"].transform("nunique") > 1
df = df[~bentrok & ~kunci.duplicated()]
print("Dibuang:", len(kunci) - len(df), "baris (judul kembar atau labelnya bertentangan)")
print("Sisa data:", len(df))


def buat_tfidf():
    """Huruf dikecilkan, lalu tiap kata dan pasangan kata diberi bobot TF-IDF.
    Tanda ! dan ? ikut dihitung karena bisa menjadi ciri clickbait."""
    return TfidfVectorizer(lowercase=True, token_pattern=r"\w+|[!?]",
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True)


# ---------------- 3. PEMBAGIAN DATA (80% : 20%) ----------------
print("\n===== 3. PEMBAGIAN DATA =====")
X_latih, X_uji, y_latih, y_uji = train_test_split(
    df["title"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
print("Data latih:", len(X_latih), "| data uji:", len(X_uji))

# ---------------- 4. MEMBANDINGKAN MODEL ----------------
# Model dipilih lewat cross-validation di data latih, bukan data uji.
print("\n===== 4. PERBANDINGAN MODEL (5-fold cross-validation, data latih) =====")
model = {
    "Baseline (tebak satu kelas)": make_pipeline(buat_tfidf(), DummyClassifier(strategy="most_frequent")),
    "Naive Bayes": make_pipeline(buat_tfidf(), MultinomialNB()),
    "Logistic Regression": make_pipeline(buat_tfidf(), LogisticRegression(max_iter=2000)),
    "SVM": make_pipeline(buat_tfidf(), CalibratedClassifierCV(LinearSVC(), cv=5)),
}
lipatan = StratifiedKFold(5, shuffle=True, random_state=42)
hasil = []
for nama, m in model.items():
    cv = cross_validate(m, X_latih, y_latih, cv=lipatan, scoring=["accuracy", "f1_macro"])
    hasil.append({"Model": nama, "Akurasi": cv["test_accuracy"].mean(),
                  "F1 makro": cv["test_f1_macro"].mean(),
                  "Simpangan F1": cv["test_f1_macro"].std()})
hasil = pd.DataFrame(hasil).sort_values("F1 makro", ascending=False)
print(hasil.round(3).to_string(index=False))
terbaik = hasil.iloc[0]["Model"]
print("Model terpilih:", terbaik)

# ---------------- 5. EVALUASI AKHIR ----------------
print("\n===== 5. EVALUASI AKHIR (data uji) =====")
akhir = model[terbaik].fit(X_latih, y_latih)
prediksi = akhir.predict(X_uji)
print(f"Akurasi baseline: {(y_uji == 'non-clickbait').mean():.3f}")
print(f"Akurasi model   : {accuracy_score(y_uji, prediksi):.3f}")
print(f"F1 makro model  : {f1_score(y_uji, prediksi, average='macro'):.3f}")
cm = confusion_matrix(y_uji, prediksi, labels=KELAS)
print("\nConfusion matrix (baris = aktual, kolom = prediksi):")
print(pd.DataFrame(cm, index=KELAS, columns=KELAS).to_string())
print("\n" + classification_report(y_uji, prediksi, labels=KELAS, digits=3))
joblib.dump(akhir, "model.joblib")

# ---------------- 6. VISUALISASI ----------------
urut = hasil.sort_values("F1 makro")
fig, a = plt.subplots(figsize=(8, 3.5))
b = a.barh(urut["Model"], urut["F1 makro"], color="#2a78a8")
a.bar_label(b, fmt="%.3f", padding=4)
a.set_xlim(0, 1)
a.set_xlabel("F1 makro (cross-validation)")
a.set_title("Perbandingan model")
fig.tight_layout()
fig.savefig("output/1_perbandingan_model.png", dpi=150)

fig, a = plt.subplots(figsize=(5.4, 4.4))
ConfusionMatrixDisplay(cm, display_labels=KELAS).plot(ax=a, cmap="Blues", colorbar=False)
a.set(xlabel="Prediksi", ylabel="Aktual", title=f"Confusion matrix: {terbaik}")
fig.tight_layout()
fig.savefig("output/2_confusion_matrix.png", dpi=150)

# Bobot Logistic Regression dipakai karena paling mudah dibaca.
lr = model["Logistic Regression"].fit(X_latih, y_latih)
tanda = 1 if lr[-1].classes_[1] == "clickbait" else -1
bobot = pd.Series(lr[-1].coef_[0] * tanda, index=lr[0].get_feature_names_out()).sort_values()
pilih = pd.concat([bobot.head(10), bobot.tail(10)])
print("Kata paling condong ke clickbait    :", ", ".join(bobot.tail(10).index[::-1]))
print("Kata paling condong ke non-clickbait:", ", ".join(bobot.head(10).index))
fig, a = plt.subplots(figsize=(7, 5.5))
a.barh(pilih.index, pilih, color=["#2a78a8" if v < 0 else "#d9622b" for v in pilih])
a.axvline(0, color="black", lw=0.8)
a.set_xlabel("Bobot (kiri: non-clickbait, kanan: clickbait)")
a.set_title("Kata yang paling berpengaruh (Logistic Regression)")
fig.tight_layout()
fig.savefig("output/3_kata_berpengaruh.png", dpi=150)
