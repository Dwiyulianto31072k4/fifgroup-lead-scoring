# Model Files

## Files yang Dibutuhkan

Folder ini harus berisi file-file berikut:

### 1. `stage1_model.pkl` (WAJIB)
Model untuk Stage 1 (Contactability/Delivered prediction)
- Format: Pickle file
- Model type: XGBoost, Random Forest, atau Logistic Regression

### 2. `stage2_model.pkl` (WAJIB)
Model untuk Stage 2 (Booking prediction)
- Format: Pickle file
- Model type: XGBoost, Random Forest, atau Logistic Regression

### 3. `preprocessor.pkl` (OPSIONAL)
Configuration untuk preprocessing
- Format: Pickle file berisi dictionary dengan keys:
  - `num_medians`: Dictionary median untuk numerical columns
  - `cat_modes`: Dictionary mode untuk categorical columns
  - `cat_mappings`: Dictionary mapping untuk encoding categorical

---

## Cara Generate Model Files dari Notebook

Tambahkan code berikut di akhir notebook Anda setelah training selesai:

```python
import pickle

# =============================================
# SAVE STAGE 1 MODEL
# =============================================
# Ganti 'best_xgb_stage1' dengan nama variable model Stage 1 Anda
with open('stage1_model.pkl', 'wb') as f:
    pickle.dump(best_xgb_stage1, f)

print("✅ Stage 1 model saved!")

# =============================================
# SAVE STAGE 2 MODEL
# =============================================
# Ganti 'best_xgb_stage2' dengan nama variable model Stage 2 Anda
with open('stage2_model.pkl', 'wb') as f:
    pickle.dump(best_xgb_stage2, f)

print("✅ Stage 2 model saved!")

# =============================================
# SAVE PREPROCESSOR CONFIG (Opsional tapi Recommended)
# =============================================
preprocessor_config = {
    'num_medians': num_medians_1,  # dari Stage 1 preprocessing
    'cat_modes': cat_modes_1,       # dari Stage 1 preprocessing
    'cat_mappings': cat_mappings_1  # dari Stage 1 preprocessing
}

with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor_config, f)

print("✅ Preprocessor config saved!")
```

---

## Download dari Google Colab

Jika Anda menggunakan Google Colab:

```python
from google.colab import files

# Download semua files
files.download('stage1_model.pkl')
files.download('stage2_model.pkl')
files.download('preprocessor.pkl')
```

---

## Catatan Penting

1. **Pastikan model sudah di-fit** sebelum disimpan
2. **Pastikan versi library** (scikit-learn, xgboost) di notebook dan di production sama
3. Jika tidak ada `preprocessor.pkl`, aplikasi akan fit preprocessing dari data yang diupload (kurang akurat)

---

## Troubleshooting

### Error: "Model files tidak ditemukan"
- Pastikan file `.pkl` sudah ada di folder `models/`
- Pastikan nama file sesuai: `stage1_model.pkl`, `stage2_model.pkl`

### Error: "Unpickling error"
- Kemungkinan versi library berbeda
- Coba re-export model dengan versi library yang sama

### Error saat prediksi
- Pastikan jumlah dan urutan features sama antara training dan prediction
- Cek apakah `preprocessor.pkl` sudah sesuai
