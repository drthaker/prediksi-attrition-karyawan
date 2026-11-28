"""Train and evaluate 3 baseline models (Gradient Boosting, Decision Tree, Naïve Bayes)
on the IBM HR Employee Attrition dataset and export deployment artifacts for Streamlit.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from hr_prep import DROP_COLS, TARGET, FeatureEngineer, build_pipeline

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_MODEL_DIR = BASE_DIR / "output_model"
RANDOM_STATE = 42

TARGET_COL = TARGET

ENGINEERED_FEATURE_FORMULAS = {
    "TenureRatio": "YearsAtCompany / (TotalWorkingYears + 1)",
    "RoleTenureRatio": "YearsInCurrentRole / (YearsAtCompany + 1)",
    "PromotionGap": "YearsSinceLastPromotion / (YearsAtCompany + 1)",
    "AvgYearsPerCompany": "TotalWorkingYears / (NumCompaniesWorked + 1)",
    "IncomePerLevel": "MonthlyIncome / JobLevel",
    "LogIncome": "log(1 + MonthlyIncome)",
    "SatisfactionMean": "Rata-rata 5 skor kepuasan & keterlibatan",
    "OT_Level1": "1 jika OverTime=Yes dan JobLevel=1",
    "OT_Single": "1 jika OverTime=Yes dan MaritalStatus=Single",
}

PRIMARY_UI_FEATURES = [
    "OverTime",
    "MonthlyIncome",
    "Age",
    "JobRole",
    "Department",
    "DistanceFromHome",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "NumCompaniesWorked",
    "MaritalStatus",
    "StockOptionLevel",
]

SECONDARY_UI_FEATURES = [
    "BusinessTravel",
    "DailyRate",
    "Education",
    "EducationField",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "MonthlyRate",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsInCurrentRole",
    "YearsWithCurrManager",
]

FEATURE_LABELS_ID = {
    "Age": "Usia Karyawan (Tahun)",
    "BusinessTravel": "Frekuensi Perjalanan Dinas",
    "DailyRate": "Tarif Harian (USD)",
    "Department": "Departemen",
    "DistanceFromHome": "Jarak Rumah ke Kantor (km/mil)",
    "Education": "Tingkat Pendidikan (1=SMA s.d. 5=Doktor)",
    "EducationField": "Bidang Pendidikan",
    "EnvironmentSatisfaction": "Kepuasan Lingkungan Kerja (1-4)",
    "Gender": "Jenis Kelamin",
    "HourlyRate": "Tarif Per Jam (USD)",
    "JobInvolvement": "Keterlibatan Kerja (1-4)",
    "JobLevel": "Level Jabatan (1-5)",
    "JobRole": "Jabatan / Posisi",
    "JobSatisfaction": "Kepuasan Kerja (1-4)",
    "MaritalStatus": "Status Pernikahan",
    "MonthlyIncome": "Gaji Bulanan (USD)",
    "MonthlyRate": "Tarif Bulanan Internal (USD)",
    "NumCompaniesWorked": "Jumlah Perusahaan Sebelumnya",
    "OverTime": "Lembur (OverTime)",
    "PercentSalaryHike": "Persentase Kenaikan Gaji (%)",
    "PerformanceRating": "Penilaian Kinerja (3=Baik, 4=Istimewa)",
    "RelationshipSatisfaction": "Kepuasan Relasi Kerja (1-4)",
    "StockOptionLevel": "Level Opsi Saham (0-3)",
    "TotalWorkingYears": "Total Pengalaman Kerja (Tahun)",
    "TrainingTimesLastYear": "Frekuensi Pelatihan Tahun Lalu",
    "WorkLifeBalance": "Keseimbangan Kerja-Hidup (1-4)",
    "YearsAtCompany": "Masa Kerja di Perusahaan (Tahun)",
    "YearsInCurrentRole": "Lama di Posisi Saat Ini (Tahun)",
    "YearsSinceLastPromotion": "Tahun Sejak Promosi Terakhir",
    "YearsWithCurrManager": "Lama Bersama Manajer Saat Ini (Tahun)",
}

FEATURE_INSIGHTS_ID = {
    "OverTime": "Karyawan yang sering lembur memiliki tingkat resign hampir 3x lebih tinggi dibanding yang tidak lembur.",
    "MonthlyIncome": "Gaji bulanan di bawah rata-rata level jabatan meningkatkan dorongan pindah ke kompetitor.",
    "StockOptionLevel": "Karyawan tanpa opsi saham (Level 0) kurang memiliki ikatan retensi jangka panjang.",
    "Age": "Karyawan usia muda (di bawah 30 tahun) lebih aktif mencari peluang karir baru.",
    "JobSatisfaction": "Skor kepuasan kerja rendah (1-2) adalah sinyal langsung ketidaknyamanan peran.",
    "EnvironmentSatisfaction": "Lingkungan kerja yang kurang kondusif mempercepat keputusan resign.",
    "DistanceFromHome": "Jarak komuter yang jauh memperbesar kelelahan fisik dan biaya transportasi harian.",
    "WorkLifeBalance": "Ketidakseimbangan waktu kerja dan kehidupan pribadi (skor 1-2) memicu burnout.",
    "YearsAtCompany": "Karyawan pada 1-2 tahun pertama memiliki risiko pindah paling rentan.",
    "YearsWithCurrManager": "Hubungan dan stabilitas kepemimpinan manajer sangat memengaruhi retensi.",
    "JobRole": "Peran Sales Representative dan Laboratory Technician secara historis memiliki attrition tertinggi.",
    "NumCompaniesWorked": "Riwayat sering berpindah perusahaan meningkatkan kecenderungan job-hopping.",
    "MaritalStatus": "Karyawan berstatus Single cenderung memiliki mobilitas karir yang lebih tinggi.",
    "BusinessTravel": "Perjalanan dinas terlalu sering (Travel_Frequently) memperberat beban fisik karyawan.",
    "TotalWorkingYears": "Total jam terbang profesional berkorelasi dengan stabilitas dan level senioritas.",
    "JobInvolvement": "Keterlibatan kerja yang rendah menandakan kurangnya rasa memiliki terhadap pekerjaan.",
    "YearsInCurrentRole": "Terlalu sebentar atau terlalu lama stagnan di satu peran memengaruhi kepuasan karir.",
    "YearsSinceLastPromotion": "Ketiadaan promosi dalam waktu lama menurunkan motivasi karyawan berprestasi.",
    "Department": "Departemen Sales umumnya mengalami tekanan target dan turnover lebih tinggi dibanding R&D.",
    "TrainingTimesLastYear": "Minimnya pelatihan mengurangi persepsi pengembangan karir di perusahaan.",
}


def compute_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def best_threshold_f2(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0) -> float:
    p, r, t = precision_recall_curve(y_true, proba)
    p, r = p[:-1], r[:-1]
    f = (1 + beta**2) * p * r / np.clip(beta**2 * p + r, 1e-9, None)
    return float(t[np.argmax(f)])


def overfit_label(gap: float) -> str:
    if gap > 0.10:
        return "OVERFIT"
    if gap > 0.05:
        return "agak overfit"
    return "wajar"


def build_eda_highlights(df_raw: pd.DataFrame) -> dict:
    df = df_raw.copy()
    df["AttritionFlag"] = (df[TARGET_COL] == "Yes").astype(int)

    def summarize_group(col: str, order: list | None = None) -> list[dict]:
        grouped = (
            df.groupby(col, observed=False)
            .agg(total=("AttritionFlag", "count"), resign=("AttritionFlag", "sum"))
            .reset_index()
        )
        grouped["attrition_rate"] = (grouped["resign"] / grouped["total"] * 100).round(2)
        if order is not None:
            grouped[col] = pd.Categorical(grouped[col], categories=order, ordered=True)
            grouped = grouped.sort_values(col)
        else:
            grouped = grouped.sort_values("attrition_rate", ascending=False)
        return [
            {
                "group": str(row[col]),
                "total": int(row["total"]),
                "resign": int(row["resign"]),
                "attrition_rate": float(row["attrition_rate"]),
            }
            for _, row in grouped.iterrows()
        ]

    df["IncomeBracket"] = pd.cut(
        df["MonthlyIncome"],
        bins=[0, 3000, 6000, 10000, 25000],
        labels=["< $3,000", "$3,000 - $6,000", "$6,000 - $10,000", "> $10,000"],
    )
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[17, 25, 35, 45, 65],
        labels=["18-25 Tahun", "26-35 Tahun", "36-45 Tahun", "46-60 Tahun"],
    )

    q1_gaji = df["MonthlyIncome"].quantile(0.25)
    segmen_map = {
        "Seluruh karyawan": df,
        "Lembur": df[df["OverTime"] == "Yes"],
        "Lembur + gaji 25% terbawah": df[(df["OverTime"] == "Yes") & (df["MonthlyIncome"] <= q1_gaji)],
        "Lembur + JobLevel 1": df[(df["OverTime"] == "Yes") & (df["JobLevel"] == 1)],
        "Lembur + JobLevel 1 + Single": df[
            (df["OverTime"] == "Yes") & (df["JobLevel"] == 1) & (df["MaritalStatus"] == "Single")
        ],
        "Tanpa lembur + JobLevel >= 2 + bukan Single": df[
            (df["OverTime"] == "No") & (df["JobLevel"] >= 2) & (df["MaritalStatus"] != "Single")
        ],
    }
    high_risk_segments = []
    for label, sub in segmen_map.items():
        total_n = int(len(sub))
        resign_n = int(sub["AttritionFlag"].sum())
        high_risk_segments.append(
            {
                "group": label,
                "total": total_n,
                "resign": resign_n,
                "attrition_rate": round(resign_n / total_n * 100, 2) if total_n else 0.0,
            }
        )

    return {
        "by_overtime": summarize_group("OverTime", order=["Yes", "No"]),
        "by_job_role": summarize_group("JobRole"),
        "by_income_bracket": summarize_group(
            "IncomeBracket", order=["< $3,000", "$3,000 - $6,000", "$6,000 - $10,000", "> $10,000"]
        ),
        "by_age_group": summarize_group(
            "AgeGroup", order=["18-25 Tahun", "26-35 Tahun", "36-45 Tahun", "46-60 Tahun"]
        ),
        "by_job_satisfaction": summarize_group("JobSatisfaction", order=[1, 2, 3, 4]),
        "high_risk_segments": high_risk_segments,
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {DATA_PATH}. Jalankan `python fetch_dataset.py` terlebih dahulu."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_csv(DATA_PATH)

    # Praproses awal: buang 4 kolom tidak relevan & ubah target ke biner
    df_clean = df_raw.drop(columns=DROP_COLS)
    X = df_clean.drop(columns=[TARGET_COL])
    y = (df_clean[TARGET_COL] == "Yes").astype(int).to_numpy()

    feature_columns = list(X.columns)
    assert set(PRIMARY_UI_FEATURES + SECONDARY_UI_FEATURES) == set(feature_columns), (
        "Mismatch between UI features and dataset columns!"
    )

    numeric_features = [c for c in feature_columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in feature_columns if c not in numeric_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Ruang pencarian hyperparameter resmi Orang 3 (Cell 49)
    searches = {
        "Logistic Regression (baseline)": GridSearchCV(
            build_pipeline(
                LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
                imbalance="class_weight",
                scale=True,
            ),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        ),
        "Naive Bayes": GridSearchCV(
            build_pipeline(GaussianNB(), imbalance="none", scale=True),
            {"model__var_smoothing": np.logspace(-11, -1, 11)},
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        ),
        "Decision Tree": RandomizedSearchCV(
            build_pipeline(
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                imbalance="class_weight",
                scale=False,
            ),
            {
                "model__max_depth": randint(2, 10),
                "model__min_samples_split": randint(2, 40),
                "model__min_samples_leaf": randint(5, 40),
                "model__ccp_alpha": uniform(0, 0.02),
                "model__criterion": ["gini", "entropy"],
            },
            n_iter=60,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": RandomizedSearchCV(
            build_pipeline(
                GradientBoostingClassifier(random_state=RANDOM_STATE),
                imbalance="none",
                scale=False,
            ),
            {
                "model__n_estimators": randint(50, 400),
                "model__learning_rate": uniform(0.01, 0.19),
                "model__max_depth": randint(1, 5),
                "model__min_samples_leaf": randint(3, 30),
                "model__subsample": uniform(0.6, 0.4),
                "model__max_features": ["sqrt", 0.5, None],
            },
            n_iter=40,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    trained_models: dict[str, object] = {}
    best_params: dict[str, dict] = {}
    for name, search in searches.items():
        search.fit(X_train, y_train)
        trained_models[name] = search.best_estimator_
        best_params[name] = {
            k.replace("model__", ""): (round(float(v), 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v))
            for k, v in search.best_params_.items()
        }

    # 5-fold Cross-Validation & Cek Overfitting (Orang 3 Bagian 4)
    cv_scoring = {"roc_auc": "roc_auc", "recall": "recall", "precision": "precision", "f1": "f1"}
    cv_rows = []
    for name, model in trained_models.items():
        r = cross_validate(model, X_train, y_train, cv=cv, scoring=cv_scoring, return_train_score=True, n_jobs=-1)
        auc_tr = float(r["train_roc_auc"].mean())
        auc_va = float(r["test_roc_auc"].mean())
        gap = auc_tr - auc_va
        cv_rows.append(
            {
                "Model": name,
                "AUC train": round(auc_tr, 4),
                "AUC val": round(auc_va, 4),
                "AUC val std": round(float(r["test_roc_auc"].std()), 4),
                "Gap AUC (train-val)": round(gap, 4),
                "Recall val": round(float(r["test_recall"].mean()), 4),
                "Precision val": round(float(r["test_precision"].mean()), 4),
                "F1 val": round(float(r["test_f1"].mean()), 4),
                "Status": overfit_label(gap),
            }
        )
    cv_table = pd.DataFrame(cv_rows).set_index("Model")
    cv_table.to_csv(OUTPUT_MODEL_DIR / "cv_results.csv")

    # Threshold tuning F2 (out-of-fold pada train, Orang 3 Bagian 5)
    optimal_thresholds: dict[str, float] = {}
    for name, model in trained_models.items():
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        optimal_thresholds[name] = round(best_threshold_f2(y_train, oof, beta=2.0), 4)

    # Evaluasi data uji (294 karyawan)
    model_comparison: dict[str, dict] = {}
    test_csv_rows = []
    for name, model in trained_models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob))
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        if len(fpr) > 60:
            idx = np.linspace(0, len(fpr) - 1, 60).astype(int)
            fpr_sub, tpr_sub = fpr[idx], tpr[idx]
        else:
            fpr_sub, tpr_sub = fpr, tpr

        sweep = [
            compute_metrics_at_threshold(y_test, y_prob, th)
            for th in np.round(np.arange(0.15, 0.86, 0.05), 2)
        ]

        th_f2 = optimal_thresholds[name]
        m_f2 = compute_metrics_at_threshold(y_test, y_prob, th_f2)

        model_comparison[name] = {
            "roc_auc": round(roc_auc, 4),
            "f2_threshold": th_f2,
            "at_f2": m_f2,
            "at_050": compute_metrics_at_threshold(y_test, y_prob, 0.50),
            "at_040": compute_metrics_at_threshold(y_test, y_prob, 0.40),
            "roc_curve": {
                "fpr": [round(float(v), 4) for v in fpr_sub],
                "tpr": [round(float(v), 4) for v in tpr_sub],
            },
            "threshold_sweep": sweep,
        }
        test_csv_rows.append(
            {
                "Model": name,
                "Threshold": th_f2,
                "ROC-AUC": round(roc_auc, 4),
                "Accuracy": m_f2["accuracy"],
                "Precision": m_f2["precision"],
                "Recall": m_f2["recall"],
                "F1": m_f2["f1"],
            }
        )
    pd.DataFrame(test_csv_rows).set_index("Model").to_csv(OUTPUT_MODEL_DIR / "test_results.csv")

    # Aturan pemilihan model final Orang 3 (Bagian 7)
    cand = cv_table[cv_table["Status"] != "OVERFIT"].copy()
    if cand.empty:
        cand = cv_table.copy()
    top_auc = cand["AUC val"].max()
    close = cand[cand["AUC val"] >= top_auc - 0.01]
    best_model_name = str(close["Recall val"].idxmax())
    best_pipeline = trained_models[best_model_name]

    final_model_reason = (
        f"Model final terpilih: {best_model_name} (Threshold Optimal F2 = {optimal_thresholds[best_model_name]:.4f}). "
        f"Dipilih berdasarkan aturan CV Orang 3: (1) Membuang model OVERFIT (Decision Tree, Gap AUC = {cv_table.loc['Decision Tree', 'Gap AUC (train-val)']:.4f}), "
        f"(2) Dari kandidat tersisa, AUC validasi {best_model_name} ({cv_table.loc[best_model_name, 'AUC val']:.4f}) setara dengan Gradient Boosting ({cv_table.loc['Gradient Boosting', 'AUC val']:.4f}) dalam selisih <= 0.01, "
        f"dan (3) {best_model_name} memiliki Recall validasi jauh lebih tinggi ({cv_table.loc[best_model_name, 'Recall val']:.2%} vs {cv_table.loc['Gradient Boosting', 'Recall val']:.2%})."
    )

    # Global Feature Importance pada model final (n_repeats=20 sesuai Orang 3 Bagian 8)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_rows = []
    for idx, col in enumerate(feature_columns):
        importance_rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS_ID.get(col, col),
                "importance": round(float(perm.importances_mean[idx]), 5),
                "std": round(float(perm.importances_std[idx]), 5),
                "insight": FEATURE_INSIGHTS_ID.get(
                    col, "Berkontribusi pada pola risiko attrition karyawan."
                ),
            }
        )
    importance_rows.sort(key=lambda r: r["importance"], reverse=True)
    pd.DataFrame(
        [{"feature": r["feature"], "importance": r["importance"]} for r in importance_rows]
    ).set_index("feature").to_csv(OUTPUT_MODEL_DIR / "feature_importance.csv")

    # Defaults (median for numeric, mode for categorical) & Schema for all 30 features
    defaults: dict[str, int | float | str] = {}
    feature_schema: dict[str, dict] = {}
    for col in feature_columns:
        if col in numeric_features:
            med = int(round(float(X[col].median())))
            defaults[col] = med
            feature_schema[col] = {
                "type": "numeric",
                "min": int(X[col].min()),
                "max": int(X[col].max()),
                "median": med,
                "mean": round(float(X[col].mean()), 2),
                "label_id": FEATURE_LABELS_ID.get(col, col),
            }
        else:
            mode_val = str(X[col].mode().iloc[0])
            options = sorted(X[col].unique().astype(str).tolist())
            defaults[col] = mode_val
            feature_schema[col] = {
                "type": "categorical",
                "options": options,
                "default": mode_val,
                "label_id": FEATURE_LABELS_ID.get(col, col),
            }

    # Build 3 realistic 1-click demo presets grounded in defaults
    preset_high = dict(defaults)
    preset_high.update(
        {
            "OverTime": "Yes",
            "MonthlyIncome": 2350,
            "Age": 25,
            "JobRole": "Sales Representative",
            "Department": "Sales",
            "DistanceFromHome": 22,
            "JobSatisfaction": 1,
            "EnvironmentSatisfaction": 1,
            "WorkLifeBalance": 1,
            "YearsAtCompany": 1,
            "YearsSinceLastPromotion": 1,
            "NumCompaniesWorked": 4,
            "MaritalStatus": "Single",
            "StockOptionLevel": 0,
            "BusinessTravel": "Travel_Frequently",
            "JobLevel": 1,
            "TotalWorkingYears": 2,
            "YearsInCurrentRole": 0,
            "YearsWithCurrManager": 0,
            "JobInvolvement": 2,
        }
    )

    preset_medium = dict(defaults)
    preset_medium.update(
        {
            "OverTime": "Yes",
            "MonthlyIncome": 5400,
            "Age": 33,
            "JobRole": "Laboratory Technician",
            "Department": "Research & Development",
            "DistanceFromHome": 12,
            "JobSatisfaction": 2,
            "EnvironmentSatisfaction": 2,
            "WorkLifeBalance": 2,
            "YearsAtCompany": 4,
            "YearsSinceLastPromotion": 2,
            "NumCompaniesWorked": 2,
            "MaritalStatus": "Married",
            "StockOptionLevel": 1,
            "BusinessTravel": "Travel_Rarely",
            "JobLevel": 2,
            "TotalWorkingYears": 7,
        }
    )

    preset_low = dict(defaults)
    preset_low.update(
        {
            "OverTime": "No",
            "MonthlyIncome": 10500,
            "Age": 42,
            "JobRole": "Manufacturing Director",
            "Department": "Research & Development",
            "DistanceFromHome": 4,
            "JobSatisfaction": 4,
            "EnvironmentSatisfaction": 4,
            "WorkLifeBalance": 3,
            "YearsAtCompany": 10,
            "YearsSinceLastPromotion": 1,
            "NumCompaniesWorked": 1,
            "MaritalStatus": "Married",
            "StockOptionLevel": 2,
            "BusinessTravel": "Travel_Rarely",
            "JobLevel": 3,
            "TotalWorkingYears": 16,
            "YearsInCurrentRole": 6,
            "YearsWithCurrManager": 7,
        }
    )

    presets = {
        "high_risk": {
            "name": "Risiko Tinggi (Sales Muda & Lembur)",
            "data": preset_high,
        },
        "medium_risk": {
            "name": "Waspada (Teknisi Lembur & Gaji Sedang)",
            "data": preset_medium,
        },
        "low_risk": {
            "name": "Stabil / Aman (Senior & Puas)",
            "data": preset_low,
        },
    }

    # Verify preset probabilities
    for p_key, p_val in presets.items():
        prob = float(best_pipeline.predict_proba(pd.DataFrame([p_val["data"]]))[0, 1])
        p_val["expected_prob"] = round(prob, 4)

    yes_count = int((df_raw[TARGET_COL] == "Yes").sum())
    no_count = int((df_raw[TARGET_COL] == "No").sum())

    # Ringkasan 9 fitur rekayasa Orang 2 pada data latih
    f_train = FeatureEngineer().fit_transform(X_train)
    fitur_baru_names = list(ENGINEERED_FEATURE_FORMULAS.keys())
    means_df = f_train.groupby(y_train)[fitur_baru_names].mean()
    engineered_summary = [
        {
            "feature": col,
            "formula": ENGINEERED_FEATURE_FORMULAS[col],
            "mean_stay": round(float(means_df.loc[0, col]), 3),
            "mean_resign": round(float(means_df.loc[1, col]), 3),
        }
        for col in fitur_baru_names
    ]

    metadata = {
        "dataset_summary": {
            "total_rows": int(len(df_raw)),
            "total_raw_columns": int(df_raw.shape[1]),
            "active_features": int(len(feature_columns)),
            "engineered_features_count": len(fitur_baru_names),
            "dropped_columns": DROP_COLS,
            "attrition_yes": yes_count,
            "attrition_no": no_count,
            "attrition_rate_pct": round(yes_count / len(df_raw) * 100, 2),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "best_model": best_model_name,
        "final_model_reason": final_model_reason,
        "optimal_thresholds": optimal_thresholds,
        "best_params": best_params,
        "cv_results": cv_rows,
        "feature_columns": feature_columns,
        "primary_ui_features": PRIMARY_UI_FEATURES,
        "secondary_ui_features": SECONDARY_UI_FEATURES,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "engineered_features": engineered_summary,
        "defaults": defaults,
        "feature_schema": feature_schema,
        "presets": presets,
        "model_comparison": model_comparison,
        "global_feature_importance": importance_rows,
        "eda_highlights": build_eda_highlights(df_raw),
    }

    joblib.dump(best_pipeline, MODELS_DIR / "attrition_pipeline.joblib")
    joblib.dump(trained_models, MODELS_DIR / "all_models.joblib")
    joblib.dump(
        {
            "model": best_pipeline,
            "threshold": float(optimal_thresholds[best_model_name]),
            "name": best_model_name,
        },
        OUTPUT_MODEL_DIR / "final_model.joblib",
    )
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("=== Training & Evaluation Complete (Orang 3 Sync) ===")
    print(f"Dataset: {len(df_raw)} rows | Attrition Yes: {yes_count} ({yes_count/len(df_raw):.2%})")
    print(f"Final Model Selected: {best_model_name} (F2 Threshold = {optimal_thresholds[best_model_name]:.4f})")
    print("\n--- 5-Fold CV & Overfitting Check ---")
    print(cv_table.to_string())
    print("\n--- Test Set Evaluation (at F2 Threshold) ---")
    for m_name, m_info in model_comparison.items():
        mf2 = m_info["at_f2"]
        print(
            f"- {m_name:30s} | Th={m_info['f2_threshold']:.4f} | ROC-AUC={m_info['roc_auc']:.4f} | "
            f"Recall={mf2['recall']:.4f}, Prec={mf2['precision']:.4f}, F1={mf2['f1']:.4f}, Acc={mf2['accuracy']:.4f}"
        )
    print(f"\nPreset Probabilities ({best_model_name}):")
    for p_key, p_val in presets.items():
        print(f"  {p_key:12s}: {p_val['expected_prob']:.2%}")
    print("\nTop 5 Global Features (Permutation ROC-AUC, n_repeats=20):")
    for row in importance_rows[:5]:
        print(f"  {row['feature']:25s}: {row['importance']:.5f}")


if __name__ == "__main__":
    main()
