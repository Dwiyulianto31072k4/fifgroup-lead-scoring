# 🎯 FIFGROUP Lead Scoring System

Two-Stage Machine Learning untuk Optimasi Prioritas Follow-Up Telesales

## 📋 Overview

Sistem ini menggunakan pendekatan Two-Stage Machine Learning untuk memprioritaskan leads:

| Stage | Target | Deskripsi |
|-------|--------|-----------|
| Stage 1 | Contactability | Memprediksi probabilitas lead bisa dihubungi |
| Stage 2 | Booking | Memprediksi probabilitas booking jika sudah dihubungi |
| Final Score | Combined | `P(Delivered) × P(Booking\|Delivered)` |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Tambahkan Model Files ⚠️ PENTING

Copy file model ke folder `models/`:
- `stage1_model.pkl` (WAJIB)
- `stage2_model.pkl` (WAJIB)
- `preprocessor.pkl` (OPSIONAL)

> 📖 Lihat `models/README.md` untuk cara generate file model dari notebook

### 3. Jalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser: `http://localhost:8501`

---

## 📁 Struktur Folder

```
fifgroup_lead_scoring/
├── app.py                 # Main Streamlit application
├── config.py              # Configuration (columns, thresholds)
├── requirements.txt       # Python dependencies
├── README.md              # Dokumentasi ini
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py   # Feature engineering & preprocessing
│   └── prediction.py      # Prediction logic
├── models/
│   ├── README.md          # Instruksi model files
│   ├── stage1_model.pkl   # ← TAMBAHKAN INI
│   ├── stage2_model.pkl   # ← TAMBAHKAN INI
│   └── preprocessor.pkl   # ← TAMBAHKAN INI (opsional)
├── data/
│   └── sample_leads.csv   # Sample data untuk testing
└── .streamlit/
    └── config.toml        # Streamlit theme config
```

---

## 🔧 Yang Perlu Anda Lakukan

### ✅ Checklist Sebelum Deploy

1. [ ] **Generate model files dari notebook**
   
   Tambahkan code berikut di akhir notebook:
   
   ```python
   import pickle
   
   # Save Stage 1 model (ganti variable name sesuai notebook Anda)
   with open('stage1_model.pkl', 'wb') as f:
       pickle.dump(tuned_model_stage1, f)
   
   # Save Stage 2 model
   with open('stage2_model.pkl', 'wb') as f:
       pickle.dump(tuned_model_stage2, f)
   
   # Save preprocessor config
   preprocessor_config = {
       'num_medians': num_medians_1,
       'cat_modes': cat_modes_1,
       'cat_mappings': cat_mappings_1
   }
   with open('preprocessor.pkl', 'wb') as f:
       pickle.dump(preprocessor_config, f)
   ```

2. [ ] **Download model files** (dari Colab: `files.download()`)

3. [ ] **Copy ke folder `models/`**

4. [ ] **Test dengan sample data**:
   ```bash
   streamlit run app.py
   ```
   Upload file `data/sample_leads.csv` untuk testing

---

## 📊 Fitur Aplikasi

### 1. Batch Prediction
- Upload CSV/Excel dengan multiple leads
- Download template untuk format yang benar
- Download hasil dalam format CSV
- Filter by priority (HIGH/MEDIUM/LOW)

### 2. Single Lead Test
- Input manual untuk demo/testing
- Hasil langsung ditampilkan

### 3. Dashboard
- Visualisasi distribusi priority
- Score distribution histogram
- Scatter plot Stage 1 vs Stage 2
- Lift analysis by decile

### 4. Guide
- Quick start guide
- Interpretasi hasil
- FAQ
- Technical documentation

---

## ⚙️ Konfigurasi

Edit `config.py` untuk mengubah:

```python
# Priority thresholds
PRIORITY_THRESHOLDS = {
    'HIGH': 10.0,      # >= 10% → HIGH
    'MEDIUM': 5.0,     # >= 5% → MEDIUM
    'LOW': 0.0         # < 5% → LOW
}

# Model thresholds
STAGE1_THRESHOLD = 0.45
STAGE2_THRESHOLD = 0.15
```

---

## 🛠️ Troubleshooting

### "Model files tidak ditemukan"
- Pastikan file `.pkl` ada di folder `models/`
- Cek nama file: `stage1_model.pkl`, `stage2_model.pkl`

### "Error saat prediksi"
- Pastikan versi library sama antara training dan production
- Cek apakah semua required columns ada di data

### "Hasil prediksi tidak akurat"
- Pastikan `preprocessor.pkl` sudah di-generate dari notebook
- Tanpa preprocessor, aplikasi akan fit ulang dari data upload

---

## 📞 Support

Hubungi Data Science Team untuk:
- Model retraining
- Bug reports
- Feature requests

---

## 📄 License

Internal use only - PT Federal International Finance (FIFGROUP)
