"""
APLIKASI WEB DETEKSI JUDUL CLICKBAIT (Streamlit)
Cara pakai: python -m streamlit run app.py
Butuh model.joblib (hasil latih_model.py).
"""
import joblib
import streamlit as st


@st.cache_resource
def muat_model():
    return joblib.load("model.joblib")


st.set_page_config(page_title="Deteksi Judul Clickbait", layout="centered")
st.title("Deteksi Judul Clickbait")
st.write("Ketik judul berita berbahasa Indonesia, lalu model akan memprediksi "
         "apakah judul itu **clickbait** atau **bukan**.")

with st.form("cek"):
    judul = st.text_input("Judul berita", max_chars=200,
                          placeholder="Contoh: Begini Cara Mudah Menghemat Kuota Internet")
    kirim = st.form_submit_button("Cek judul", type="primary")

if kirim:
    model = muat_model()
    if len(judul.split()) < 3:
        st.error("Tulis judul minimal 3 kata.")
    elif model[0].transform([judul]).nnz == 0:
        st.error("Tidak ada kata yang dikenali model. Coba judul berita berbahasa Indonesia.")
    else:
        peluang = dict(zip(model.classes_, model.predict_proba([judul])[0]))
        clickbait = peluang["clickbait"] >= 0.5
        st.subheader("Hasil: clickbait" if clickbait else "Hasil: bukan clickbait")
        st.progress(float(peluang["clickbait"]), text=f"Clickbait: {peluang['clickbait']:.0%}")
        st.progress(float(peluang["non-clickbait"]), text=f"Bukan clickbait: {peluang['non-clickbait']:.0%}")

st.caption("Model hanya menilai gaya judul, bukan benar atau tidaknya isi berita. "
           "Data latih: CLICK-ID (William & Sari, 2020).")
