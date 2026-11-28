# Prediksi Attrition Karyawan (HR Early Warning System)

Aplikasi purwarupa **Streamlit** dan *pipeline* **scikit-learn** untuk memprediksi risiko *resign* (attrition) karyawan berdasarkan dataset IBM HR Analytics (`1.470` karyawan, `30` fitur aktif + `9` fitur rekayasa dari `hr_prep.py`).

Model utama yang digunakan adalah **Logistic Regression (`class_weight="balanced"`)** dengan kalibrasi ambang batas (*threshold*) **F2 = `0,5738`** guna memprioritaskan deteksi dini karyawan berisiko (**Recall**).

---

## Fitur Aplikasi (`app.py`)

1. **Prediksi & Solusi HR (`Tab 1`)**
   - 3 profil skenario demo (`Kasus 1: Risiko Tinggi`, `Kasus 2: Waspada`, `Kasus 3: Aman / Stabil`) serta tombol `Reset ke Default`.
   - Pengaturan 14 fitur utama (dan 16 fitur pelengkap yang otomatis terisi nilai median/modus).
   - Skor probabilitas *resign*, tier risiko, grafik kontribusi lokal top 6 faktor, prioritas tindakan HR, dan simulator intervensi **What-If**.
   - Sidebar mendukung pergantian 4 model hasil tuning (`Logistic Regression`, `Gradient Boosting`, `Naive Bayes`, `Decision Tree`) maupun unggah file `.joblib`/`.pkl` kustom.

2. **Evaluasi Model & Insight Bisnis (`Tab 2`)**
   - Tabel *5-fold Cross-Validation* + pemeriksaan *overfitting*.
   - Perbandingan performa Data Uji (`294` karyawan) pada **Threshold Optimal F2** vs **Threshold 0.50**, Kurva ROC, dan *Confusion Matrix*.
   - *Permutation Feature Importance* (20 repeats), eksplorasi tingkat *resign* (EDA), 9 fitur rekayasa, ringkasan SHAP per kelompok bisnis, dan simulasi prioritas 4 program retensi HR.

3. **Arsitektur HRIS & ROI Bisnis (`Tab 3`)**
   - Diagram arsitektur integrasi HRIS -> API/Model (`final_model.joblib` + `hr_prep.py`) -> Dashboard HR & Notifikasi Otomatis -> Pemantauan & Pembaruan Model Berkala.
   - Kalkulator simulasi penghematan biaya retensi (ROI) tahunan.

---

## Cara Menjalankan Aplikasi Secara Lokal

Karena artefak model terlatih sudah tersedia di folder `models/`, aplikasi bisa langsung dijalankan tanpa mengunduh dataset ulang.

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Melatih Ulang Model dari Awal (Opsional)

Jika ingin mengunduh dataset asli ke folder `data/` (diabaikan oleh Git) dan melatih ulang seluruh model:

```bash
python fetch_dataset.py --require-real
python train_baseline.py
```

---

## Ringkasan Performa Model pada Data Uji (`294` Karyawan)

| Model | Threshold F2 | ROC-AUC | Recall | Precision | F1-Score | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Final)** | **0.5738** | **0.8134** | **63.83%** | **41.67%** | **50.42%** | **79.93%** |
| Gradient Boosting | 0.1760 | 0.8170 | 74.47% | 40.70% | 52.63% | 78.57% |
| Naive Bayes | 0.3274 | 0.8039 | 78.72% | 34.58% | 48.05% | 72.79% |
| Decision Tree | 0.4972 | 0.6635 | 57.45% | 25.00% | 34.84% | 65.65% |

---

## Struktur Direktori

```text
prediksi-attrition-karyawan/
|-- app.py                     # Aplikasi utama Streamlit (3 tab)
|-- hr_prep.py                 # Transformer FeatureEngineer (+9 fitur) & builder pipeline
|-- train_baseline.py          # Pelatihan 4 model, 5-fold CV tuning, threshold F2 & ekspor artefak
|-- fetch_dataset.py           # Utilitas pengunduh dataset IBM HR Analytics
|-- requirements.txt           # Daftar dependensi Python
|-- ARCHITECTURE.md            # Dokumentasi arsitektur integrasi HRIS & alur sistem
|-- models/
|   |-- all_models.joblib      # Kumpulan 4 pipeline model terlatih
|   |-- attrition_pipeline.joblib
|   `-- model_metadata.json    # Metadata, schema fitur, hasil CV/test, EDA & skenario demo
`-- output_model/
    |-- final_model.joblib     # Paket model final {'model', 'threshold', 'name'}
    |-- cv_results.csv         # Hasil 5-fold Cross-Validation & cek overfitting
    |-- test_results.csv       # Ringkasan metrik evaluasi pada data uji
    `-- feature_importance.csv # Skor Permutation Importance (20 repeats)
```
