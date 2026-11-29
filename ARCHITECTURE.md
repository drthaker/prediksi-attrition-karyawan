# Arsitektur Integrasi Sistem Prediksi Resign (Employee Attrition) ke HRIS

Dokumen ini disusun khusus untuk kebutuhan **Orang 5 (Deployment & Presentasi)** sebagai acuan teknis purwarupa aplikasi ([app.py](app.py)) serta bahan resmi **Slide 9 (Arsitektur Integrasi Model ke Sistem HR)** dan **Slide 10 (Demo Aplikasi Prediksi dan Kesimpulan)**.

---

## 1. Diagram Arsitektur Integrasi End-to-End (Sesuai Slide 9)

Alur utama: **Data HRIS -> API / Model Service (Pipeline `.joblib` dipakai ulang) -> Dashboard HR & Notifikasi -> Pemantauan & Pembaruan Model Berkala**.

```mermaid
flowchart LR
    subgraph HRIS["1. Sumber Data HRIS"]
        A1["Core HR Database (Profil, Jabatan, Masa Kerja)"]
        A2["Payroll & Absensi (Gaji, Lembur/OverTime, Jarak)"]
        A3["Survei Kepuasan (Job, Environment, WLB)"]
    end

    subgraph API["2. API / Model Service (FastAPI / Streamlit)"]
        subgraph PIPE["Reusable Pipeline (final_model.joblib + hr_prep.py)"]
            B1["FeatureEngineer: Drop 7 noise & buat +9 fitur baru"]
            B2["ColumnTransformer: StandardScaler + OneHotEncoder"]
            B3["Logistic Regression (class_weight=balanced, Th=0.651)"]
        end
        B4["Explainability (SHAP / Kontribusi Faktor Lokal)"]
    end

    subgraph OUT["3. Output Operasional HR"]
        C1["Dashboard HR (Daftar Pantau, Faktor Individu, What-If)"]
        C2["Notifikasi Otomatis (Email / Slack HRBP & Manajer)"]
    end

    subgraph MON["4. Pemantauan & Pembaruan Berkala"]
        D1["Catat Hasil Retensi Aktual (3-6 Bulan)"]
        D2["Pantau Data Drift & Metrik (Recall / ROC-AUC)"]
        D3["Retraining Berkala Tiap 6 Bulan & Update .joblib"]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    B1 --> B2 --> B3 --> B4
    B4 --> C1
    B4 --> C2
    C1 --> D1
    C2 --> D1
    D1 --> D2 --> D3 --> PIPE
```

---

## 2. Alur Operasional: Batch Bulanan vs Simulasi On-Demand

```mermaid
sequenceDiagram
    autonumber
    participant HRIS as Database HRIS (Core, Payroll, Survei)
    participant API as API / Model Service (final_model.joblib)
    participant DASH as Dashboard HR (Streamlit)
    participant NOTIF as Layanan Notifikasi (Email / Slack)
    participant HR as HRBP & Manajer

    Note over HRIS,HR: Skenario A: Batch Scoring Bulanan (Otomatis)
    HRIS->>API: Kirim snapshot 27 fitur karyawan aktif (akhir bulan)
    API->>API: Pipeline hr_prep.py (+9 fitur) + Scaling/Encoding + Logistic Regression
    API->>DASH: Perbarui daftar pantau skor probabilitas & top faktor pemicu
    API->>NOTIF: Trigger alert untuk karyawan dengan Probabilitas >= 0.651 (Threshold F2)
    NOTIF-->>HR: Kirim ringkasan karyawan prioritas intervensi dini

    Note over HRIS,HR: Skenario B: Simulasi On-Demand / What-If (Real-Time)
    HR->>DASH: Input 14 fitur utama karyawan baru / profil berisiko
    DASH->>API: Panggil ulang pipeline .joblib (13 fitur lain otomatis median/modus)
    API-->>DASH: Skor risiko, 6 faktor penyebab lokal, rekomendasi & hasil What-If
    HR->>HRIS: Catat hasil intervensi untuk pemantauan & retraining tiap 6 bulan
```

---

## 3. Kontrak Reusable Pipeline (`.joblib` + `hr_prep.py`)

```mermaid
flowchart TD
    IN1["Input Form UI: 14 Fitur Utama (Demo Cepat)"]
    IN2["Input Pelengkap / HRIS: 13 Fitur Lain (Otomatis Median/Modus)"]
    IN1 --> MERGE["Penggabungan 27 Fitur Standar IBM HR"]
    IN2 --> MERGE
    MERGE --> FE["hr_prep.FeatureEngineer: Drop 7 kolom noise & hitung +9 fitur rekayasa"]
    FE --> CT["ColumnTransformer: StandardScaler + OneHotEncoder (55 fitur encoded)"]
    CT --> LR["Model Final Orang 3: Logistic Regression (C=0.3, class_weight=balanced)"]
    LR --> PROB["Probabilitas Resign: P(Attrition = Yes)"]
    PROB --> THR{"Bandingkan dengan Threshold Optimal F2 (0.6505)"}
    THR -->|">= 0.80"| HIGH["RISIKO TINGGI: Prioritas Intervensi Segera"]
    THR -->|"0.651 - 0.800"| MED["WASPADA: Evaluasi Lembur & Stay Interview"]
    THR -->|"< 0.651"| LOW["STABIL / AMAN: Pertahankan Engagement Rutin"]
```

---

## 4. Ringkasan Komponen Arsitektur (Sesuai Implementasi Tim)

| Lapisan | Komponen | Input / Output & Tanggung Jawab Teknis | Jadwal Eksekusi |
|---|---|---|---|
| **1. Data HRIS** | Core HR, Payroll, Absensi, Survei | Menyediakan 27 fitur aktif karyawan (gaji, lembur, jabatan, masa kerja, jarak rumah, dan skor kepuasan). | Sinkronisasi snapshot tiap akhir bulan |
| **2. API / Model Service** | FastAPI / Streamlit + `final_model.joblib` + `hr_prep.py` | **Pipeline `.joblib` dipakai ulang** tanpa menulis ulang praproses: membuang 7 kolom noise (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`, `DailyRate`, `HourlyRate`, `MonthlyRate`), menghitung 9 fitur rekayasa (`TenureRatio`, `RoleTenureRatio`, `PromotionGap`, `AvgYearsPerCompany`, `IncomePerLevel`, `LogIncome`, `SatisfactionMean`, `OT_Level1`, `OT_Single`), encoding/scaling, dan inferensi `Logistic Regression` (Threshold Optimal F2 `0.6505`). | Batch bulanan & real-time on-demand |
| **3. Dashboard HR & Notifikasi** | Streamlit (`app.py`) & Alert Email/Slack | Menampilkan daftar pantau prioritas, probabilitas resign, penjelasan faktor per individu, simulasi *What-If*, serta mengirim notifikasi otomatis ke HRBP/manajer saat skor `>= 65.1%`. | Tindak lanjut mingguan / real-time |
| **4. Pemantauan & Pembaruan Model** | Monitoring Drift & Retraining Loop | Mencatat status retensi aktual karyawan 3–6 bulan setelah intervensi, memantau penurunan **Recall** (`0.60`) / **ROC-AUC** (`0.827`) serta *data drift*, lalu melatih ulang dan mengganti file `final_model.joblib`. | Audit triwulanan & retraining tiap 6 bulan |

---

## 5. Ringkasan Bahan Slide 9 & Slide 10 (Siap Pakai)

### Slide 9 — Arsitektur Integrasi Model ke Sistem HR
1. **Alur End-to-End:** `Data HRIS` -> `API / Model Service` -> `Dashboard HR` & `Notifikasi Otomatis`.
2. **Pipeline `.joblib` Dipakai Ulang:** Praproses (`hr_prep.py`: buang 7 kolom noise + 9 fitur baru + `ColumnTransformer`) dan model final `Logistic Regression` dikemas dalam satu file `final_model.joblib` agar konsisten dari training hingga produksi.
3. **Pemantauan & Pembaruan Berkala:** Hasil retensi aktual 3–6 bulan menjadi umpan balik untuk memantau *data drift*, menjaga performa **Recall** & **ROC-AUC**, dan melakukan *retraining* tiap 6 bulan.

### Slide 10 — Demo Aplikasi Prediksi & 3 Poin Kesimpulan
1. **Faktor Utama Resign Teridentifikasi Jelas:** Pada dataset tidak seimbang (`16,1%` resign dari `1.470` karyawan), pemicu terkuat secara konsisten pada EDA, *Permutation Importance*, dan SHAP adalah **lembur berlebih**, **gaji rendah untuk levelnya (JobLevel 1)**, dan **masa adaptasi peran baru (0–2 tahun)**.
2. **Model Final Andal sebagai Alat Prioritas HR:** **Logistic Regression** (`C=0,3`, `class_weight`, threshold F2 `0,651`) terpilih karena stabil/tidak *overfit* (status CV `wajar`) dan mudah dijelaskan, dengan **ROC-AUC `0,827`**, **Accuracy `84,7%`**, **Precision `51,9%`**, dan **Recall `60%`** pada data uji; kelompok risiko tinggi terbukti memiliki tingkat resign aktual **`51,9%`** (`3,2x` rata-rata).
3. **Intervensi Dini Berdampak Finansial Positif:** Paket prioritas **pengurangan lembur (ROI 3,65) + pembatasan dinas luar (ROI 3,38) + program keterlibatan (ROI 0,73)** diperkirakan menurunkan risiko kelompok rawan sekitar **`38%`** (sekitar `33` resign dicegah, ROI gabungan **`2,3`**), dengan implementasi awal via *pilot* 3–6 bulan dan tata kelola privasi data.
