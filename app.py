import streamlit as st
import re
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ===============================
# PREPROCESSING
# ===============================
def datacleaning(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)
    text = re.sub(r'#[A-Za-z0-9_]+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.strip()
    return text

def case_folding(text):
    return text.lower()

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def stemming(text):
    return stemmer.stem(text)

def text_processing(text):
    text = datacleaning(text)
    text = case_folding(text)
    text = stemming(text)
    return text

# ===============================
# LOAD MODEL & TOKENIZER
# ===============================
model = load_model(
    "model_gru.keras",
    compile=False,
    safe_mode=False
)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 100

# ===============================
# STREAMLIT APP
# ===============================
st.title("Analisis Sentimen Masyarakat terhadap Menteri Keuangan Baru")
st.write("**Masukkan teks untuk mengetahui sentimen: POSITIF, NETRAL, atau NEGATIF**")

input_text = st.text_area("Masukkan teks:")

if st.button("Deteksi"):
    if input_text.strip() == "":
        st.warning("Teks tidak boleh kosong")
    else:
        clean_text = text_processing(input_text)

        seq = tokenizer.texts_to_sequences([clean_text])
        pad_seq = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

        pred = model.predict(pad_seq)[0]   # contoh: [0.1, 0.7, 0.2]
        label = np.argmax(pred)

        if label == 0:
            hasil = "NEGATIF"
            st.error(f"Hasil Analisis: **{hasil}** 😠")
        elif label == 1:
            hasil = "NETRAL"
            st.info(f"Hasil Analisis: **{hasil}** 😐")
        else:
            hasil = "POSITIF"
            st.success(f"Hasil Analisis: **{hasil}** 😊")

# ===============================
# BACKGROUND
# ===============================
import base64

def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("bg.jpg")
