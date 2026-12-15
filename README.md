# 💼 Adult Census Income — Streamlit ML Web App

Aplikasi web Machine Learning interaktif berbasis **Streamlit** untuk memprediksi apakah pendapatan tahunan individu melampaui **$50,000 USD/tahun (`>50K`)** atau tidak (`<=50K`) menggunakan dataset **UCI Adult Census Income** (32.561 baris).

Proyek ini mencakup alur lengkap dari **EDA standar hingga evaluasi metrik dan live deployment** di **Streamlit Community Cloud**.

---

## ✨ Fitur Utama

1. **🏠 Overview & Dataset Explorer**
   - KPI ringkasan dataset (jumlah sampel, fitur, rasio kelas `>50K`, model terbaik).
   - Eksplorasi data interaktif dengan filter `income`, `sex`, dan `education` serta tombol unduh CSV.
   - Kamus data (*Data Dictionary*) lengkap.
2. **📊 Exploratory Data Analysis (EDA)**
   - Deteksi kualitas data (*missing values* `'?'` dan baris duplikat).
   - Analisis univariat numerik (Histogram & Boxplot) serta statistik deskriptif per kelas.
   - Analisis kategorikal (jumlah individu & peluang `>50K` per kategori + tabel crosstab).
   - Matriks korelasi fitur numerik & ringkasan temuan utama.
3. **⚙️ Preprocessing & Feature Engineering**
   - Pembersihan spasi, penghapusan 24 baris duplikat, penanganan `'?'`.
   - Seleksi fitur (`drop fnlwgt`, eliminasi redudansi `education` vs `education_num`) dan fitur baru `net_capital`.
   - `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) & *Stratified Train-Test Split*.
4. **🤖 Modeling & Evaluation Metrics**
   - Leaderboard perbandingan 4 model: **Logistic Regression**, **Decision Tree**, **Random Forest**, dan **HistGradientBoosting**.
   - Metrik lengkap: **Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, **Confusion Matrix**, **Classification Report**, **ROC & PR Curve**, dan **Permutation Feature Importance**.
   - **Lab Eksperimen Interaktif** untuk melatih ulang model dengan `test_size`, strategi missing, dan `class_weight='balanced'` secara langsung.
5. **🔮 Live Prediction & Deployment**
   - **Prediksi Individu**: Form interaktif dengan *preset cepat*, pengaturan *decision threshold*, probabilitas, serta perbandingan profil terhadap rata-rata dataset.
   - **Prediksi Batch CSV**: Unduh template CSV, unggah CSV baru, dan unduh hasil prediksi massal.

---

## 📁 Struktur Proyek

```text
├── .streamlit/
│   └── config.toml          # Konfigurasi tema & server Streamlit
├── data/
│   └── adult.csv            # Dataset Adult Census Income (32.561 baris)
├── models/
│   └── trained_bundle.joblib # Bundle model & metrik terlatih (1.92 MB)
├── src/
│   ├── __init__.py
│   ├── charts.py            # Visualisasi interaktif Altair
│   ├── data_loader.py       # Loader, pembersihan & metadata fitur
│   └── modeling.py          # Pipeline scikit-learn, metrik & persistensi
├── app.py                   # Aplikasi utama Streamlit
├── train.py                 # Script pelatihan ulang model offline
├── requirements.txt         # Dependensi untuk Streamlit Community Cloud
└── README.md
```

---

## 💻 Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Untuk melatih ulang dan memperbarui file `models/trained_bundle.joblib`:

```bash
python train.py
```

---

## ☁️ Cara Deploy Gratis ke GitHub & Streamlit Community Cloud

1. **Inisialisasi Git & Push ke GitHub**
   - Buat repositori baru di [github.com/new](https://github.com/new) (misalnya `adult-census-income-streamlit`, pilih *Public*).
   - Jalankan perintah berikut di folder proyek ini:
     ```bash
     git init
     git add .
     git commit -m "Initial commit: Adult Census Income Streamlit ML App"
     git branch -M main
     git remote add origin https://github.com/<USERNAME_GITHUB>/<NAMA_REPO>.git
     git push -u origin main
     ```
2. **Deploy ke Streamlit Community Cloud**
   - Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun **GitHub**.
   - Klik **Create app** / **New app**.
   - Pilih **Repository** Anda, **Branch**: `main`, dan **Main file path**: `app.py`.
   - Klik **Deploy!** dan tunggu proses instalasi dependensi hingga aplikasi live dengan URL publik `https://<app-name>.streamlit.app`.
