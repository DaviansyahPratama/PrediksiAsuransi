# Aplikasi Web Prediksi Biaya Asuransi Kesehatan

Aplikasi web interaktif berbasis **Python + Streamlit** dengan antarmuka berbahasa Indonesia untuk memprediksi estimasi biaya medis tahunan (`charges`, dalam USD) menggunakan model regresi **Gradient Boosting**.

> **Catatan:** Hasil prediksi pada aplikasi ini hanya merupakan **estimasi statistik untuk keperluan pembelajaran**, bukan penawaran polis resmi, diagnosis medis, maupun nasihat finansial.

---

## Struktur Proyek

```text
prediksi-asuransi-kesehatan/
├── .streamlit/
│   └── config.toml          # Konfigurasi tema tampilan responsif
├── data/
│   └── insurance.csv        # Dataset asuransi kesehatan (letakkan file Anda di sini)
├── model/
│   ├── model_gb.pkl         # Model Gradient Boosting terlatih
│   ├── scaler.pkl           # StandardScaler untuk kolom ['age', 'bmi', 'children']
│   └── kolom_fitur.pkl      # Daftar 18 kolom fitur sesuai urutan training
├── app.py                   # Aplikasi utama Streamlit (3 halaman)
├── requirements.txt         # Daftar dependensi Python
└── README.md                # Dokumentasi & panduan menjalankan / deploy
```

---

## Fitur Aplikasi

1. **Halaman "Prediksi"**
   - Form input: `age` (18–100), `sex` (`male`/`female`), `bmi` (10–60), `children` (0–10), `smoker` (`yes`/`no`), dan `region` (`northeast`/`northwest`/`southeast`/`southwest`).
   - Validasi input dengan pesan error berbahasa Indonesia yang jelas.
   - Preprocessing identik dengan fase training (`bmi_category`, `age_group`, `smoker_obese`, one-hot encoding, `reindex` ke 18 kolom `kolom_fitur.pkl`, `StandardScaler.transform`, dan transformasi balik `np.expm1()`).
   - Menampilkan estimasi biaya medis dalam Dolar AS (`$`) dengan format ribuan rapi, kategori BMI, kelompok usia, serta status faktor risiko `smoker_obese`.

2. **Halaman "Eksplorasi Data"**
   - Ringkasan `data/insurance.csv` (jumlah baris, kolom, rata-rata, median, dan statistik deskriptif).
   - Histogram distribusi `charges` lengkap dengan garis rata-rata dan median.
   - Boxplot `charges` berdasarkan status `smoker`.
   - Grafik interaktif & tabel rata-rata `charges` per kelompok yang dapat dipilih pengguna (`smoker`, `region`, `sex`, `children`, `bmi_category`, `age_group`).

3. **Halaman "Tentang Model"**
   - Ringkasan alur persiapan data (*preprocessing pipeline*).
   - Metrik evaluasi model terpilih (**MAE: 2.006,39** | **RMSE: 4.205,27** | **R² uji: 0,904**).
   - Perbandingan tiga model (**Linear Regression**, **Random Forest**, **Gradient Boosting**).
   - Visualisasi fitur terpenting (*feature importance*) langsung dari `model_gb.pkl`.

---

## Persiapan File Sebelum Menjalankan

Pastikan Anda menyalin file hasil training ke folder masing-masing:
- `model/model_gb.pkl`
- `model/scaler.pkl`
- `model/kolom_fitur.pkl`
- `data/insurance.csv`

---

## Menjalankan Secara Lokal

1. **Buka terminal** dan masuk ke direktori proyek:
   ```bash
   cd prediksi-asuransi-kesehatan
   ```

2. **Buat dan aktifkan virtual environment** (disarankan):
   - **Windows (PowerShell / CMD):**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Setelah berjalan, buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`).

---

## Cara Deploy ke Streamlit Community Cloud

1. **Siapkan repositori GitHub**:
   - Buat repositori baru di GitHub (misalnya `prediksi-asuransi-kesehatan`).
   - Pastikan file `app.py`, `requirements.txt`, `.streamlit/config.toml`, folder `model/` (berisi ketiga file `.pkl`), dan folder `data/` (berisi `insurance.csv`) sudah di-*commit* dan di-*push* ke GitHub.
   ```bash
   git init
   git add .
   git commit -m "Inisialisasi aplikasi prediksi biaya asuransi kesehatan"
   git branch -M main
   git remote add origin https://github.com/<username-github>/<nama-repo>.git
   git push -u origin main
   ```

2. **Deploy di Streamlit Community Cloud**:
   - Buka [https://share.streamlit.io](https://share.streamlit.io) dan masuk menggunakan akun GitHub Anda.
   - Klik **Create app** (atau **New app**).
   - Pilih **Repository**, **Branch** (`main`), dan isi **Main file path** dengan `app.py`.
   - *(Opsional)* Pada **Advanced settings**, pilih versi Python yang sesuai dengan lingkungan training model Anda (misalnya Python 3.10 atau 3.11).
   - Klik **Deploy** dan tunggu proses instalasi paket dari `requirements.txt` selesai.

3. **Tips Kompatibilitas `.pkl`**:
   - Jika muncul peringatan/error kompatibilitas `scikit-learn` saat memuat `.pkl` di cloud, samakan versi `scikit-learn`, `numpy`, dan `joblib` di `requirements.txt` dengan versi yang digunakan saat menyimpan file `.pkl` tersebut (misalnya `scikit-learn==1.4.2`).
