"""Purwarupa Aplikasi Prediksi Employee Attrition & Rekomendasi Intervensi HR.

Peran: Orang 5 (Deployment & Presentasi)
Didesain dengan alur 3 langkah yang jelas untuk demo, pengujian, dan interpretasi bisnis:
1. Tab 1: Prediksi & Solusi HR (3 Langkah: Pilih Skenario/Profil -> Cek Risiko & Penyebab -> Tindakan & What-If)
2. Tab 2: Evaluasi Model & Insight Bisnis (Perbandingan 4 Model, Confusion Matrix, Feature Importance, EDA & Insight Orang 4)
3. Tab 3: Arsitektur HRIS & ROI Bisnis (Diagram Arsitektur HRIS Slide 9, Kalkulator Penghematan, Panduan Teknis)
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import hr_prep  # noqa: F401  # Diperlukan agar joblib.load dapat membaca FeatureEngineer Orang 2

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

MODEL_FILE_MAP = {
    "Logistic Regression (Model Final Orang 3)": "Logistic Regression (baseline)",
    "Gradient Boosting (Tuned Orang 3)": "Gradient Boosting",
    "Naive Bayes (Tuned Orang 3)": "Naive Bayes",
    "Decision Tree (Tuned Orang 3)": "Decision Tree",
}

SATISFACTION_LABELS = {
    1: "1 - Sangat Rendah",
    2: "2 - Sedang",
    3: "3 - Tinggi",
    4: "4 - Sangat Tinggi",
}

EDUCATION_LABELS = {
    1: "1 - SMA / Sederajat",
    2: "2 - Diploma / College",
    3: "3 - Sarjana (S1)",
    4: "4 - Magister (S2)",
    5: "5 - Doktor (S3)",
}

STOCK_LABELS = {
    0: "0 - Tidak Ada Opsi Saham",
    1: "1 - Level Dasar",
    2: "2 - Level Menengah",
    3: "3 - Level Eksekutif",
}

PERFORMANCE_LABELS = {
    3: "3 - Baik (Excellent)",
    4: "4 - Istimewa (Outstanding)",
}

SHORT_LABELS_ID = {
    "Age": "Usia (Tahun)",
    "MaritalStatus": "Status Pernikahan",
    "DistanceFromHome": "Jarak Rumah (km)",
    "YearsAtCompany": "Masa Kerja (Tahun)",
    "YearsSinceLastPromotion": "Tahun Sejak Promosi",
    "NumCompaniesWorked": "Jml Perusahaan Lama",
    "OverTime": "Lembur (OverTime)",
    "JobSatisfaction": "Kepuasan Kerja",
    "EnvironmentSatisfaction": "Kepuasan Lingkungan",
    "WorkLifeBalance": "Work-Life Balance",
    "Department": "Departemen",
    "JobRole": "Jabatan / Posisi",
    "MonthlyIncome": "Gaji Bulanan (USD)",
    "StockOptionLevel": "Level Opsi Saham",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-baseweb="tab-list"] {
            gap: 8px;
        }
        [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 14px;
            background-color: rgba(148, 163, 184, 0.10);
            border: 1px solid rgba(148, 163, 184, 0.22);
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background-color: rgba(59, 130, 246, 0.16);
            border-color: rgba(59, 130, 246, 0.60);
            font-weight: 700;
        }
        [data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 10px 14px;
        }
        .step-guide-box {
            background-color: rgba(59, 130, 246, 0.08);
            border: 1px solid rgba(59, 130, 246, 0.28);
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 14px;
            font-size: 14px;
            line-height: 1.5;
        }
        .profile-summary-bar {
            background-color: rgba(148, 163, 184, 0.10);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 9px 14px;
            margin-top: 8px;
            font-size: 13.5px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_metadata(path: Path = METADATA_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_cached_models(meta_mtime: float, models_mtime: float) -> tuple[dict[str, Any], dict[str, Any]]:
    _ = (meta_mtime, models_mtime)
    meta = load_metadata(METADATA_PATH)
    models = joblib.load(ALL_MODELS_PATH)
    return models, meta


def load_uploaded_model(uploaded_file: Any) -> tuple[Any, str | None, float | None]:
    uploaded_file.seek(0)
    try:
        obj = joblib.load(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        obj = pickle.load(uploaded_file)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("name"), obj.get("threshold")
    return obj, None, None


def build_employee_dataframe(
    inputs: dict[str, Any], defaults: dict[str, Any], feature_columns: list[str]
) -> pd.DataFrame:
    merged = {col: inputs.get(col, defaults[col]) for col in feature_columns}
    return pd.DataFrame([merged])[feature_columns]


def predict_attrition_prob(pipeline: Any, df_row: pd.DataFrame) -> float:
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(df_row)
        return float(probs[0, 1])
    pred = pipeline.predict(df_row)[0]
    return 1.0 if str(pred).lower() in ("1", "yes", "true") else 0.0


def classify_risk_tier(prob: float, threshold: float) -> tuple[str, str, str]:
    high_cut = min(0.90, max(threshold + 0.15, 0.65))
    if prob >= high_cut:
        return "RISIKO TINGGI", "#dc2626", "Prioritas intervensi segera oleh HRBP & Manajer."
    if prob >= threshold:
        return "WASPADA (BERISIKO)", "#d97706", "Melewati ambang peringatan HR — perlu diskusi retensi."
    return "STABIL / AMAN", "#059669", "Risiko di bawah ambang batas — pertahankan engagement rutin."


def compute_local_contributions(
    pipeline: Any,
    employee_row: dict[str, Any],
    defaults: dict[str, Any],
    feature_columns: list[str],
    feature_labels: dict[str, str],
) -> pd.DataFrame:
    """Compute symmetric 2-point marginal per-feature risk contribution (percentage points)
    averaging (baseline + feature_i -> baseline) and (current -> current without feature_i).
    """
    curr_df = build_employee_dataframe(employee_row, defaults, feature_columns)
    base_df = build_employee_dataframe(defaults, defaults, feature_columns)
    p_curr = predict_attrition_prob(pipeline, curr_df)
    p_base = predict_attrition_prob(pipeline, base_df)

    curr_dict = curr_df.iloc[0].to_dict()
    base_dict = base_df.iloc[0].to_dict()

    rows_add = []
    rows_rem = []
    for col in feature_columns:
        r_add = dict(base_dict)
        r_add[col] = curr_dict[col]
        rows_add.append(r_add)

        r_rem = dict(curr_dict)
        r_rem[col] = base_dict[col]
        rows_rem.append(r_rem)

    all_cf_df = pd.DataFrame(rows_add + rows_rem)[feature_columns]
    if hasattr(pipeline, "predict_proba"):
        all_probs = pipeline.predict_proba(all_cf_df)[:, 1]
    else:
        all_probs = np.array(
            [predict_attrition_prob(pipeline, all_cf_df.iloc[[i]]) for i in range(len(all_cf_df))]
        )

    n_cols = len(feature_columns)
    p_add = all_probs[:n_cols]
    p_rem = all_probs[n_cols:]

    records = []
    for idx, col in enumerate(feature_columns):
        delta_pp = 0.5 * ((float(p_add[idx]) - p_base) + (p_curr - float(p_rem[idx]))) * 100.0
        records.append(
            {
                "feature": col,
                "label": SHORT_LABELS_ID.get(col, feature_labels.get(col, col)),
                "current_value": str(curr_dict[col]),
                "baseline_value": str(base_dict[col]),
                "contribution_pp": round(delta_pp, 2),
                "abs_contribution": abs(delta_pp),
                "direction": "Mendorong Resign (+)" if delta_pp >= 0 else "Menahan Karyawan (-)",
            }
        )

    contrib_df = pd.DataFrame(records).sort_values("abs_contribution", ascending=False).reset_index(drop=True)
    return contrib_df


def generate_hr_recommendations(
    employee_row: dict[str, Any], defaults: dict[str, Any], prob: float, threshold: float
) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []

    if str(employee_row.get("OverTime")) == "Yes":
        recs.append(
            {
                "faktor": "Beban Lembur Tinggi (OverTime = Yes)",
                "prioritas": "Tinggi",
                "tindakan": "Evaluasi distribusi beban kerja tim, batasi lembur berulang, dan berikan kompensasi cuti pengganti.",
            }
        )

    income = float(employee_row.get("MonthlyIncome", defaults["MonthlyIncome"]))
    job_level = float(employee_row.get("JobLevel", defaults["JobLevel"]))
    expected_floor = max(3200.0, job_level * 2400.0)
    if income < expected_floor:
        recs.append(
            {
                "faktor": f"Kompensasi di Bawah Benchmark (${income:,.0f}/bln)",
                "prioritas": "Tinggi",
                "tindakan": "Lakukan salary benchmarking pasar dan pertimbangkan penyesuaian gaji atau bonus retensi.",
            }
        )

    if int(employee_row.get("JobSatisfaction", 3)) <= 2 or int(employee_row.get("EnvironmentSatisfaction", 3)) <= 2:
        recs.append(
            {
                "faktor": "Kepuasan Kerja / Lingkungan Rendah (Skor 1–2)",
                "prioritas": "Tinggi",
                "tindakan": "Jadwalkan 1-on-1 Stay Interview oleh HRBP dan atasan langsung dalam 2 minggu ke depan.",
            }
        )

    if int(employee_row.get("WorkLifeBalance", 3)) <= 2:
        recs.append(
            {
                "faktor": "Work-Life Balance Kurang Ideal (Skor 1–2)",
                "prioritas": "Sedang",
                "tindakan": "Terapkan jam kerja fleksibel atau opsi hybrid serta evaluasi ulang tenggat proyek tim.",
            }
        )

    if int(employee_row.get("DistanceFromHome", 1)) >= 15:
        recs.append(
            {
                "faktor": f"Jarak Komuter Jauh ({int(employee_row.get('DistanceFromHome', 1))} km)",
                "prioritas": "Sedang",
                "tindakan": "Tawarkan skema Work From Home 2 hari/minggu atau subsidi transportasi harian.",
            }
        )

    if int(employee_row.get("YearsAtCompany", 5)) <= 2:
        recs.append(
            {
                "faktor": f"Masa Kerja Awal ({int(employee_row.get('YearsAtCompany', 1))} Tahun — Fase Rentan)",
                "prioritas": "Sedang",
                "tindakan": "Perkuat program mentoring senior dan tetapkan peta jalur karir 6–12 bulan.",
            }
        )
    elif int(employee_row.get("YearsSinceLastPromotion", 0)) >= 3:
        recs.append(
            {
                "faktor": f"Belum Promosi Selama {int(employee_row.get('YearsSinceLastPromotion', 0))} Tahun",
                "prioritas": "Sedang",
                "tindakan": "Susun Individual Development Plan (IDP) atau rotasi lateral agar tidak stagnan.",
            }
        )

    if str(employee_row.get("BusinessTravel")) == "Travel_Frequently":
        recs.append(
            {
                "faktor": "Perjalanan Dinas Terlalu Sering",
                "prioritas": "Sedang",
                "tindakan": "Kurangi intensitas dinas luar kota dan rotasikan tugas lapangan ke anggota tim lain.",
            }
        )

    if int(employee_row.get("StockOptionLevel", 0)) == 0 and prob >= threshold:
        recs.append(
            {
                "faktor": "Belum Memiliki Opsi Saham / Insentif Loyalitas",
                "prioritas": "Pendukung",
                "tindakan": "Sertakan karyawan berprestasi dalam program benefit retensi jangka panjang.",
            }
        )

    if not recs:
        recs.append(
            {
                "faktor": "Profil Karyawan Relatif Stabil",
                "prioritas": "Pemeliharaan",
                "tindakan": "Pertahankan komunikasi rutin, apresiasi capaian kerja, dan review pengembangan diri berkala.",
            }
        )

    return recs


def simulate_what_if_intervention(
    pipeline: Any,
    employee_row: dict[str, Any],
    defaults: dict[str, Any],
    feature_columns: list[str],
    stop_overtime: bool = True,
    raise_income_pct: int = 15,
    improve_satisfaction: bool = True,
    grant_stock_option: bool = True,
    flexible_work_and_travel: bool = True,
) -> dict[str, Any]:
    before_df = build_employee_dataframe(employee_row, defaults, feature_columns)
    before_prob = predict_attrition_prob(pipeline, before_df)

    after_row = dict(before_df.iloc[0].to_dict())
    actions: list[str] = []

    if stop_overtime and str(after_row.get("OverTime")) == "Yes":
        after_row["OverTime"] = "No"
        actions.append("Hentikan lembur berlebih (OverTime: Yes → No)")

    if raise_income_pct > 0:
        old_inc = int(after_row["MonthlyIncome"])
        new_inc = min(19999, int(round(old_inc * (1 + raise_income_pct / 100.0))))
        if new_inc > old_inc:
            after_row["MonthlyIncome"] = new_inc
            actions.append(f"Penyesuaian gaji +{raise_income_pct}% (${old_inc:,} → ${new_inc:,})")

    if improve_satisfaction:
        changed_sat = []
        for s_col, s_name in [
            ("JobSatisfaction", "Kepuasan Kerja"),
            ("EnvironmentSatisfaction", "Lingkungan"),
            ("WorkLifeBalance", "WLB"),
        ]:
            if int(after_row[s_col]) < 3:
                after_row[s_col] = 3
                changed_sat.append(s_name)
        if changed_sat:
            actions.append(f"Tingkatkan skor {', '.join(changed_sat)} ke level 3")

    if grant_stock_option and int(after_row["StockOptionLevel"]) == 0:
        after_row["StockOptionLevel"] = 1
        actions.append("Berikan program retensi / opsi saham (Level 0 → 1)")

    if flexible_work_and_travel:
        flex_notes = []
        if str(after_row.get("BusinessTravel")) == "Travel_Frequently":
            after_row["BusinessTravel"] = "Travel_Rarely"
            flex_notes.append("kurangi dinas luar kota")
        if int(after_row.get("DistanceFromHome", 0)) > 8:
            after_row["DistanceFromHome"] = 8
            flex_notes.append("opsi kerja hybrid")
        for r_col in ("JobInvolvement", "RelationshipSatisfaction"):
            if int(after_row.get(r_col, 3)) < 3:
                after_row[r_col] = 3
        if flex_notes:
            actions.append(f"Kerja fleksibel ({', '.join(flex_notes)}) & pembinaan tim")

    after_df = build_employee_dataframe(after_row, defaults, feature_columns)
    after_prob = predict_attrition_prob(pipeline, after_df)

    return {
        "before_prob": before_prob,
        "after_prob": after_prob,
        "delta_pp": (after_prob - before_prob) * 100.0,
        "actions": actions,
    }


def calculate_hr_roi(
    headcount: int,
    attrition_rate_pct: float,
    replacement_cost_idr: float,
    model_recall: float,
    retention_success_pct: float,
    intervention_cost_idr: float,
) -> dict[str, float]:
    expected_resign = headcount * (attrition_rate_pct / 100.0)
    detected_resign = expected_resign * model_recall
    saved_employees = detected_resign * (retention_success_pct / 100.0)
    gross_savings = saved_employees * replacement_cost_idr
    total_intervention_cost = detected_resign * intervention_cost_idr
    net_savings = gross_savings - total_intervention_cost
    return {
        "expected_resign": expected_resign,
        "detected_resign": detected_resign,
        "saved_employees": saved_employees,
        "gross_savings": gross_savings,
        "total_intervention_cost": total_intervention_cost,
        "net_savings": net_savings,
    }


def init_session_defaults(defaults: dict[str, Any], feature_columns: list[str]) -> None:
    for col in feature_columns:
        key = f"feat_{col}"
        if key not in st.session_state:
            st.session_state[key] = defaults[col]


def apply_preset_callback(preset_data: dict[str, Any], feature_columns: list[str]) -> None:
    for col in feature_columns:
        if col in preset_data:
            st.session_state[f"feat_{col}"] = preset_data[col]


def render_feature_widget(col: str, schema: dict[str, Any], use_short_label: bool = False) -> Any:
    key = f"feat_{col}"
    label = SHORT_LABELS_ID.get(col, schema.get("label_id", col)) if use_short_label else schema.get("label_id", col)

    if schema["type"] == "categorical":
        return st.selectbox(label, options=schema["options"], key=key)

    min_v = int(schema["min"])
    max_v = int(schema["max"])

    if col in (
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "WorkLifeBalance",
        "JobInvolvement",
        "RelationshipSatisfaction",
    ):
        return st.selectbox(
            label,
            options=[1, 2, 3, 4],
            format_func=lambda v: SATISFACTION_LABELS.get(v, str(v)),
            key=key,
        )
    if col == "StockOptionLevel":
        return st.selectbox(
            label,
            options=[0, 1, 2, 3],
            format_func=lambda v: STOCK_LABELS.get(v, str(v)),
            key=key,
        )
    if col == "Education":
        return st.selectbox(
            label,
            options=[1, 2, 3, 4, 5],
            format_func=lambda v: EDUCATION_LABELS.get(v, str(v)),
            key=key,
        )
    if col == "PerformanceRating":
        return st.selectbox(
            label,
            options=[3, 4],
            format_func=lambda v: PERFORMANCE_LABELS.get(v, str(v)),
            key=key,
        )
    if col in ("MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate"):
        step = 100 if col in ("MonthlyIncome", "MonthlyRate") else 5
        return st.number_input(label, min_value=min_v, max_value=max_v, step=step, key=key)

    return st.slider(label, min_value=min_v, max_value=max_v, key=key)


def render_tab_prediction(
    active_pipeline: Any,
    active_model_label: str,
    meta: dict[str, Any],
    threshold: float,
) -> None:
    feature_columns: list[str] = meta["feature_columns"]
    defaults: dict[str, Any] = meta["defaults"]
    schema_map: dict[str, dict] = meta["feature_schema"]
    presets: dict[str, dict] = meta["presets"]
    labels_id = {c: schema_map[c]["label_id"] for c in feature_columns}

    # LANGKAH 1: Skenario Demo & Ringkasan Profil Aktif
    with st.container(border=True):
        st.markdown("#### Langkah 1 — Pilih Skenario Contoh atau Atur Profil Karyawan")
        p_col1, p_col2, p_col3, p_col4 = st.columns([1.1, 1.0, 1.0, 0.9])
        with p_col1:
            st.button(
                "Kasus 1: Risiko Tinggi",
                width="stretch",
                on_click=apply_preset_callback,
                args=(presets["high_risk"]["data"], feature_columns),
            )
        with p_col2:
            st.button(
                "Kasus 2: Waspada",
                width="stretch",
                on_click=apply_preset_callback,
                args=(presets["medium_risk"]["data"], feature_columns),
            )
        with p_col3:
            st.button(
                "Kasus 3: Aman / Stabil",
                width="stretch",
                on_click=apply_preset_callback,
                args=(presets["low_risk"]["data"], feature_columns),
            )
        with p_col4:
            st.button(
                "Reset ke Default",
                width="stretch",
                on_click=apply_preset_callback,
                args=(defaults, feature_columns),
            )

        st.markdown(
            f"""
            <div class="profile-summary-bar">
                <b>Profil Aktif Saat Ini:</b>
                Jabatan: <code>{st.session_state['feat_JobRole']}</code> &nbsp;|&nbsp;
                Usia: <b>{st.session_state['feat_Age']} thn</b> &nbsp;|&nbsp;
                Gaji: <b>${st.session_state['feat_MonthlyIncome']:,}/bln</b> &nbsp;|&nbsp;
                Lembur: <b>{st.session_state['feat_OverTime']}</b> &nbsp;|&nbsp;
                Kepuasan Kerja: <b>{st.session_state['feat_JobSatisfaction']}/4</b> &nbsp;|&nbsp;
                Masa Kerja: <b>{st.session_state['feat_YearsAtCompany']} thn</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([1.0, 1.1], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Pengaturan Profil Karyawan")
            st.caption("Pilih tab kategori di bawah untuk mengubah nilai fitur secara terstruktur:")

            sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs(
                [
                    "Lembur & Kepuasan",
                    "Jabatan & Gaji",
                    "Profil & Karir",
                    "16 Fitur Lainnya",
                ]
            )

            with sub_t1:
                render_feature_widget("OverTime", schema_map["OverTime"], use_short_label=True)
                render_feature_widget("JobSatisfaction", schema_map["JobSatisfaction"], use_short_label=True)
                render_feature_widget(
                    "EnvironmentSatisfaction", schema_map["EnvironmentSatisfaction"], use_short_label=True
                )
                render_feature_widget("WorkLifeBalance", schema_map["WorkLifeBalance"], use_short_label=True)

            with sub_t2:
                render_feature_widget("Department", schema_map["Department"], use_short_label=True)
                render_feature_widget("JobRole", schema_map["JobRole"], use_short_label=True)
                render_feature_widget("MonthlyIncome", schema_map["MonthlyIncome"], use_short_label=True)
                render_feature_widget("StockOptionLevel", schema_map["StockOptionLevel"], use_short_label=True)

            with sub_t3:
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    render_feature_widget("Age", schema_map["Age"], use_short_label=True)
                    render_feature_widget("DistanceFromHome", schema_map["DistanceFromHome"], use_short_label=True)
                    render_feature_widget(
                        "YearsSinceLastPromotion", schema_map["YearsSinceLastPromotion"], use_short_label=True
                    )
                with c_p2:
                    render_feature_widget("MaritalStatus", schema_map["MaritalStatus"], use_short_label=True)
                    render_feature_widget("YearsAtCompany", schema_map["YearsAtCompany"], use_short_label=True)
                    render_feature_widget("NumCompaniesWorked", schema_map["NumCompaniesWorked"], use_short_label=True)

            with sub_t4:
                st.caption("Otomatis terisi nilai median/modus dataset IBM HR (ubah jika ingin simulasi detail).")
                sg1, sg2 = st.columns(2)
                secondary = meta["secondary_ui_features"]
                half = len(secondary) // 2
                with sg1:
                    for col in secondary[:half]:
                        render_feature_widget(col, schema_map[col])
                with sg2:
                    for col in secondary[half:]:
                        render_feature_widget(col, schema_map[col])

    # Hitung prediksi & penjelasan lokal setelah seluruh widget dirender
    employee_row = {col: st.session_state[f"feat_{col}"] for col in feature_columns}
    df_input = build_employee_dataframe(employee_row, defaults, feature_columns)
    fe_row = hr_prep.FeatureEngineer().transform(df_input).iloc[0]
    with left_col:
        st.caption(
            f"Fitur Rekayasa Otomatis (Orang 2): "
            f"IncomePerLevel=${fe_row['IncomePerLevel']:,.0f} | "
            f"SatisfactionMean={fe_row['SatisfactionMean']:.2f}/4 | "
            f"TenureRatio={fe_row['TenureRatio']:.2f} | "
            f"OT_Level1={int(fe_row['OT_Level1'])} | "
            f"OT_Single={int(fe_row['OT_Single'])}"
        )
    prob = predict_attrition_prob(active_pipeline, df_input)
    tier_text, tier_color, tier_desc = classify_risk_tier(prob, threshold)
    comparison_text = (
        f"Probabilitas {prob:.1%} ≥ Threshold {threshold:.0%} → Berisiko Resign"
        if prob >= threshold
        else f"Probabilitas {prob:.1%} < Threshold {threshold:.0%} → Cenderung Bertahan"
    )

    with right_col:
        with st.container(border=True):
            st.markdown("#### Langkah 2 — Hasil Prediksi & Penyebab Utama")
            st.markdown(
                f"""
                <div style="border-radius:12px; padding:16px 18px; background:linear-gradient(135deg, #0f172a, #1e293b); color:white; border-left:8px solid {tier_color}; margin-bottom:10px;">
                    <div style="font-size:12px; color:#cbd5e1; text-transform:uppercase; letter-spacing:0.6px;">
                        Model: {active_model_label} | Threshold HR: {threshold:.0%}
                    </div>
                    <div style="display:flex; align-items:center; justify-content:space-between; margin-top:4px;">
                        <div style="font-size:40px; font-weight:800; line-height:1.1;">{prob:.1%}</div>
                        <div style="background:{tier_color}; padding:6px 14px; border-radius:999px; font-weight:700; font-size:13px;">
                            {tier_text}
                        </div>
                    </div>
                    <div style="margin-top:8px; font-size:13.5px; color:#f1f5f9;">
                        <b>Keputusan:</b> {comparison_text}
                    </div>
                    <div style="margin-top:3px; font-size:12.5px; color:#94a3b8;">
                        {tier_desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0))

            st.markdown("##### Top 6 Faktor Penentu pada Karyawan Ini")
            contrib_df = compute_local_contributions(
                active_pipeline, employee_row, defaults, feature_columns, labels_id
            )
            top_contrib = contrib_df.head(6).copy()
            if top_contrib["abs_contribution"].sum() > 0:
                chart_local = (
                    alt.Chart(top_contrib)
                    .mark_bar(cornerRadius=4)
                    .encode(
                        x=alt.X("contribution_pp:Q", title="Dampak Terhadap Risiko (Poin Persentase)"),
                        y=alt.Y("label:N", sort="-x", title=None),
                        color=alt.Color(
                            "direction:N",
                            scale=alt.Scale(
                                domain=["Mendorong Resign (+)", "Menahan Karyawan (-)"],
                                range=["#ef4444", "#10b981"],
                            ),
                            legend=alt.Legend(orient="bottom", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("label:N", title="Faktor"),
                            alt.Tooltip("current_value:N", title="Nilai Karyawan"),
                            alt.Tooltip("baseline_value:N", title="Nilai Baseline"),
                            alt.Tooltip("contribution_pp:Q", title="Dampak (%)", format="+.2f"),
                        ],
                    )
                    .properties(height=230)
                )
                st.altair_chart(chart_local, width="stretch")
            else:
                st.info("Semua fitur berada pada nilai default/median dataset.")

    # LANGKAH 3: Rekomendasi Tindakan & Simulasi What-If
    rec_col, sim_col = st.columns([1.0, 1.0], gap="large")

    with rec_col:
        with st.container(border=True):
            st.markdown("#### Langkah 3A — Prioritas Tindakan HR")
            st.caption("Menampilkan hingga 4 tindakan paling prioritas berdasarkan profil risiko karyawan ini:")
            recs = generate_hr_recommendations(employee_row, defaults, prob, threshold)[:4]
            for rec in recs:
                st.markdown(f"**[Prioritas {rec['prioritas']}] {rec['faktor']}**  \n{rec['tindakan']}")
                st.divider()

    with sim_col:
        with st.container(border=True):
            st.markdown('#### Langkah 3B — Simulator Intervensi "What-If"')
            st.caption("Uji seberapa besar penurunan risiko resign jika HR melakukan paket intervensi:")
            w_ot = st.checkbox("Hentikan lembur berlebih (OverTime → No)", value=True)
            w_sal = st.slider("Penyesuaian Gaji (%)", min_value=0, max_value=30, value=15, step=5)
            w_sat = st.checkbox("Perbaiki kepuasan kerja & WLB (Skor → 3)", value=True)
            w_stk = st.checkbox("Berikan opsi saham / retensi (Level → 1)", value=True)
            w_flex = st.checkbox("Kerja hybrid & kurangi dinas luar kota", value=True)

            sim = simulate_what_if_intervention(
                active_pipeline,
                employee_row,
                defaults,
                feature_columns,
                stop_overtime=w_ot,
                raise_income_pct=w_sal,
                improve_satisfaction=w_sat,
                grant_stock_option=w_stk,
                flexible_work_and_travel=w_flex,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Risiko Awal", f"{sim['before_prob']:.1%}")
            m2.metric(
                "Setelah Intervensi",
                f"{sim['after_prob']:.1%}",
                delta=f"{sim['delta_pp']:+.1f}%",
                delta_color="inverse",
            )
            m3.metric("Status Akhir", "Aman" if sim["after_prob"] < threshold else "Waspada")

            if sim["actions"]:
                st.markdown("**Aksi Simulasi Aktif:**")
                for act in sim["actions"]:
                    st.markdown(f"- {act}")
            else:
                st.info("Kondisi karyawan sudah berada pada batas aman untuk parameter simulasi ini.")


def render_tab_evaluation(meta: dict[str, Any]) -> None:
    ds = meta["dataset_summary"]
    comp = meta["model_comparison"]
    best_name = meta["best_model"]
    best_auc = comp[best_name]["roc_auc"]
    best_f2_th = comp[best_name].get("f2_threshold", 0.50)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Sampel", f"{ds['total_rows']:,} karyawan")
    k2.metric("Bertahan (No)", f"{ds['attrition_no']:,}", f"{100 - ds['attrition_rate_pct']:.1f}%")
    k3.metric("Resign (Yes)", f"{ds['attrition_yes']:,}", f"{ds['attrition_rate_pct']:.1f}%", delta_color="inverse")
    k4.metric("Model Final Orang 3", best_name, f"ROC-AUC {best_auc:.3f} | F2 Th {best_f2_th:.2f}")

    sub_eval, sub_cm, sub_eda = st.tabs(
        [
            "Perbandingan 4 Model & Cek Overfitting",
            "Confusion Matrix (Deteksi vs Terlewat)",
            "Faktor Utama Resign & EDA",
        ]
    )

    with sub_eval:
        if "final_model_reason" in meta:
            st.success(meta["final_model_reason"])

        if "cv_results" in meta:
            st.markdown("##### Tabel 1: Hasil 5-Fold Cross-Validation & Cek Overfitting (Data Latih: 1.176 Karyawan)")
            best_params_map = meta.get("best_params", {})
            cv_display_rows = []
            for r in meta["cv_results"]:
                params_str = ", ".join(f"{k}={v}" for k, v in best_params_map.get(r["Model"], {}).items())
                cv_display_rows.append(
                    {
                        "Model": r["Model"],
                        "AUC Train": r["AUC train"],
                        "AUC Val (CV)": r["AUC val"],
                        "Gap AUC": r["Gap AUC (train-val)"],
                        "Recall CV": r["Recall val"],
                        "Precision CV": r["Precision val"],
                        "F1 CV": r["F1 val"],
                        "Status": r["Status"],
                        "Best Hyperparameters": params_str,
                    }
                )
            df_cv = pd.DataFrame(cv_display_rows)
            st.dataframe(
                df_cv.style.format(
                    {
                        "AUC Train": "{:.4f}",
                        "AUC Val (CV)": "{:.4f}",
                        "Gap AUC": "{:.4f}",
                        "Recall CV": "{:.2%}",
                        "Precision CV": "{:.2%}",
                        "F1 CV": "{:.2%}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        st.markdown("##### Tabel 2: Evaluasi pada Data Uji (294 Karyawan)")
        eval_th = st.radio(
            "Pilih Ambang Batas Evaluasi Data Uji:",
            options=["at_f2", "at_050"],
            format_func=lambda k: (
                "Threshold Optimal F2 (Rekomendasi Orang 3 — Prioritas Recall)"
                if k == "at_f2"
                else "Threshold 0.50 (Standar Default)"
            ),
            horizontal=True,
        )

        rows = []
        for m_name, m_data in comp.items():
            m = m_data[eval_th]
            rows.append(
                {
                    "Model": m_name,
                    "Threshold": m["threshold"],
                    "Recall (Resign)": m["recall"],
                    "Precision (Resign)": m["precision"],
                    "F1-Score": m["f1"],
                    "ROC-AUC": m_data["roc_auc"],
                    "Accuracy": m["accuracy"],
                }
            )
        df_comp = pd.DataFrame(rows)

        st.dataframe(
            df_comp.style.format(
                {
                    "Threshold": "{:.4f}",
                    "Recall (Resign)": "{:.2%}",
                    "Precision (Resign)": "{:.2%}",
                    "F1-Score": "{:.2%}",
                    "ROC-AUC": "{:.4f}",
                    "Accuracy": "{:.2%}",
                }
            ).highlight_max(subset=["Recall (Resign)", "F1-Score", "ROC-AUC"], color="#14532d"),
            width="stretch",
            hide_index=True,
        )

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.markdown("##### Perbandingan Metrik Klasifikasi (Data Uji)")
            melted = df_comp.melt(
                id_vars="Model",
                value_vars=["Recall (Resign)", "Precision (Resign)", "F1-Score", "ROC-AUC"],
                var_name="Metrik",
                value_name="Skor",
            )
            bar_comp = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metrik:N", title=None),
                    y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 1]), title="Skor (0 - 1)"),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None)),
                    xOffset="Model:N",
                    tooltip=["Model:N", "Metrik:N", alt.Tooltip("Skor:Q", format=".4f")],
                )
                .properties(height=300)
            )
            st.altair_chart(bar_comp, width="stretch")

        with c_right:
            st.markdown("##### Kurva ROC (4 Model pada Data Uji)")
            roc_frames = []
            for m_name, m_data in comp.items():
                roc_frames.append(
                    pd.DataFrame(
                        {
                            "FPR": m_data["roc_curve"]["fpr"],
                            "TPR": m_data["roc_curve"]["tpr"],
                            "Model": f"{m_name} (AUC = {m_data['roc_auc']:.3f})",
                        }
                    )
                )
            df_roc = pd.concat(roc_frames, ignore_index=True)
            roc_line = (
                alt.Chart(df_roc)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("FPR:Q", title="False Positive Rate"),
                    y=alt.Y("TPR:Q", title="True Positive Rate (Recall)"),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Model:N", "FPR:Q", "TPR:Q"],
                )
            )
            diag = (
                alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
                .mark_line(strokeDash=[5, 5], color="gray")
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart((roc_line + diag).properties(height=300), width="stretch")

    with sub_cm:
        st.markdown(
            "**Cara Membaca Confusion Matrix untuk Bisnis HR (Data Uji = 294 Karyawan):**  \n"
            "- **TP (True Positive):** Karyawan yang benar-benar mau resign dan **berhasil terdeteksi** oleh model.  \n"
            "- **FN (False Negative):** Karyawan yang resign tetapi **terlewat** tidak terdeteksi (biaya kehilangan tertinggi!)."
        )
        cm_th = st.radio(
            "Threshold Confusion Matrix:",
            options=["at_f2", "at_050"],
            format_func=lambda k: (
                "Threshold Optimal F2 (Orang 3)" if k == "at_f2" else "Threshold 0.50 (Default)"
            ),
            horizontal=True,
            key="cm_threshold_radio",
        )
        comp_items = list(comp.items())
        for row_start in range(0, len(comp_items), 2):
            cm_cols = st.columns(2, gap="large")
            for col_idx, (m_name, m_data) in enumerate(comp_items[row_start : row_start + 2]):
                m_metrics = m_data[cm_th]
                cm = m_metrics["confusion_matrix"]
                with cm_cols[col_idx]:
                    with st.container(border=True):
                        st.markdown(f"#### {m_name}")
                        st.caption(
                            f"Threshold: {m_metrics['threshold']:.4f} | "
                            f"Recall: {m_metrics['recall']:.1%} | "
                            f"Precision: {m_metrics['precision']:.1%} | "
                            f"F1: {m_metrics['f1']:.1%}"
                        )
                        st.markdown(
                            f"""
                            | Aktual \\ Prediksi | Bertahan | Resign |
                            |---|---|---|
                            | **Aktual: Bertahan** | TN = **{cm['tn']}** | FP = **{cm['fp']}** |
                            | **Aktual: Resign** | FN = **{cm['fn']}** *(Terlewat)* | TP = **{cm['tp']}** *(Terdeteksi)* |
                            """
                        )

    with sub_eda:
        fi_col, eda_col = st.columns([1.05, 0.95], gap="large")
        with fi_col:
            with st.container(border=True):
                st.markdown(f"##### Top 15 Global Feature Importance ({best_name})")
                df_fi = pd.DataFrame(meta["global_feature_importance"][:15])
                fi_chart = (
                    alt.Chart(df_fi)
                    .mark_bar(cornerRadius=4, color="#3b82f6")
                    .encode(
                        x=alt.X("importance:Q", title="Penurunan ROC-AUC Jika Fitur Diacak (20 Repeats)"),
                        y=alt.Y("label:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("label:N", title="Fitur"),
                            alt.Tooltip("importance:Q", title="Importance", format=".4f"),
                            alt.Tooltip("insight:N", title="Makna Bisnis"),
                        ],
                    )
                    .properties(height=360)
                )
                st.altair_chart(fi_chart, width="stretch")

                st.markdown("**Insight Bisnis Top 5 Faktor:**")
                for row in meta["global_feature_importance"][:5]:
                    st.markdown(f"- **{row['label']}**: {row['insight']}")

        with eda_col:
            with st.container(border=True):
                st.markdown("##### Eksplorasi Tingkat Resign Aktual (EDA)")
                eda_options = [
                    opt
                    for opt in [
                        ("high_risk_segments", "Kombinasi Segmen Risiko (Temuan Orang 1)"),
                        ("by_overtime", "Status Lembur (OverTime)"),
                        ("by_job_role", "Jabatan / Posisi (JobRole)"),
                        ("by_income_bracket", "Kelompok Gaji Bulanan"),
                        ("by_age_group", "Kelompok Usia"),
                        ("by_job_satisfaction", "Skor Kepuasan Kerja (1-4)"),
                    ]
                    if opt[0] in meta["eda_highlights"]
                ]
                eda_choice = st.selectbox(
                    "Pilih Segmen Analisis:",
                    options=eda_options,
                    format_func=lambda item: item[1],
                )
                df_eda = pd.DataFrame(meta["eda_highlights"][eda_choice[0]])
                eda_chart = (
                    alt.Chart(df_eda)
                    .mark_bar(cornerRadius=4, color="#f97316")
                    .encode(
                        x=alt.X("attrition_rate:Q", title="Tingkat Resign / Attrition Rate (%)"),
                        y=alt.Y("group:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("group:N", title="Kategori"),
                            alt.Tooltip("total:Q", title="Total Karyawan"),
                            alt.Tooltip("resign:Q", title="Jumlah Resign"),
                            alt.Tooltip("attrition_rate:Q", title="Attrition Rate (%)", format=".2f"),
                        ],
                    )
                    .properties(height=310)
                )
                st.altair_chart(eda_chart, width="stretch")
                st.dataframe(
                    df_eda.rename(
                        columns={
                            "group": "Kategori",
                            "total": "Total",
                            "resign": "Resign",
                            "attrition_rate": "Resign Rate (%)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

        if "engineered_features" in meta:
            with st.container(border=True):
                st.markdown("##### 9 Fitur Baru Hasil Rekayasa Fitur (Orang 2 — Rata-rata Data Latih)")
                df_fe = pd.DataFrame(meta["engineered_features"]).rename(
                    columns={
                        "feature": "Nama Fitur Baru",
                        "formula": "Rumus",
                        "mean_stay": "Rata-rata Bertahan",
                        "mean_resign": "Rata-rata Resign",
                    }
                )
                st.dataframe(df_fe, width="stretch", hide_index=True)

        o4_left, o4_right = st.columns([0.95, 1.05], gap="large")
        with o4_left:
            with st.container(border=True):
                st.markdown("##### Ringkasan SHAP per Kelompok & Validasi Risiko (Orang 4)")
                df_shap_grp = pd.DataFrame(
                    [
                        {"Kelompok Faktor Bisnis": "Gaji, level & insentif", "Rata-rata |SHAP|": "~3,3"},
                        {"Kelompok Faktor Bisnis": "Masa kerja & jenjang karier", "Rata-rata |SHAP|": "~2,9"},
                        {"Kelompok Faktor Bisnis": "Beban kerja & perjalanan (3 fitur lembur = 0,76)", "Rata-rata |SHAP|": "~1,5"},
                        {"Kelompok Faktor Bisnis": "Peran & departemen", "Rata-rata |SHAP|": "~1,3"},
                        {"Kelompok Faktor Bisnis": "Kepuasan & keterlibatan", "Rata-rata |SHAP|": "~1,0"},
                        {"Kelompok Faktor Bisnis": "Profil pribadi (hanya untuk pola, bukan sanksi)", "Rata-rata |SHAP|": "~0,9"},
                    ]
                )
                st.dataframe(df_shap_grp, width="stretch", hide_index=True)

                st.caption("Validasi Tingkat Risiko Model pada Data Uji (294 Karyawan, Rata-rata Resign 16,0%):")
                df_val_tier = pd.DataFrame(
                    [
                        {"Tingkat Risiko Model": "Tinggi (>= 0,574)", "Jumlah": 72, "Resign Aktual": 30, "Rate (%)": "41,7%"},
                        {"Tingkat Risiko Model": "Sedang (0,344 - 0,573)", "Jumlah": 49, "Resign Aktual": 7, "Rate (%)": "14,3%"},
                        {"Tingkat Risiko Model": "Rendah (< 0,344)", "Jumlah": 173, "Resign Aktual": 10, "Rate (%)": "5,8%"},
                    ]
                )
                st.dataframe(df_val_tier, width="stretch", hide_index=True)

        with o4_right:
            with st.container(border=True):
                st.markdown("##### Simulasi Prioritas 4 Program Retensi HR (Orang 4)")
                st.caption("Asumsi Orang 4: tingkat adopsi 50% dan biaya penggantian karyawan 50% gaji tahunan.")
                df_prog = pd.DataFrame(
                    [
                        {
                            "Prioritas": 1,
                            "Program Retensi": "Kebijakan beban kerja / kurangi lembur",
                            "Sasaran": 186,
                            "Risiko Turun": "45,9%",
                            "Resign Dicegah": "~26",
                            "ROI": "3,65",
                        },
                        {
                            "Prioritas": 2,
                            "Program Retensi": "Batasi dinas luar terlalu sering",
                            "Sasaran": 108,
                            "Risiko Turun": "16,6%",
                            "Resign Dicegah": "~5",
                            "ROI": "3,38",
                        },
                        {
                            "Prioritas": 3,
                            "Program Retensi": "Program keterlibatan (1-on-1 & mentoring)",
                            "Sasaran": 179,
                            "Risiko Turun": "14,4%",
                            "Resign Dicegah": "~6",
                            "ROI": "0,73",
                        },
                        {
                            "Prioritas": 4,
                            "Program Retensi": "Stock option massal (perlu disaring)",
                            "Sasaran": 222,
                            "Risiko Turun": "4,8%",
                            "Resign Dicegah": "~3",
                            "ROI": "-0,73",
                        },
                    ]
                )
                st.dataframe(df_prog, width="stretch", hide_index=True)
                st.info(
                    "**Rekomendasi Paket 1 + 2 + 3 (tanpa stock option massal):** Risiko kelompok berisiko tinggi "
                    "diperkirakan turun **~38%** (sekitar **33 resign dicegah**, ROI gabungan **2,3**). "
                    "Disarankan uji coba *pilot* 3–6 bulan dengan kelompok pembanding."
                )


def render_tab_architecture(meta: dict[str, Any], active_model_key: str, threshold: float) -> None:
    st.subheader("1. Diagram Arsitektur Integrasi Model ke Sistem HR")
    st.caption(
        "Alur end-to-end sesuai rancangan deployment: Data HRIS -> API/Model Service (Pipeline .joblib dipakai ulang) "
        "-> Dashboard HR & Notifikasi -> Pemantauan & Pembaruan Model Berkala."
    )

    arch_svg = """
    <style>
      html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
    </style>
    <div style="width:100%; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
      <svg viewBox="0 0 1160 396" width="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg"
           style="display:block; border-radius:14px; background:#0b1220; border:1px solid #1e293b;">
        <defs>
          <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#60a5fa"/>
          </marker>
          <marker id="arrow-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#34d399"/>
          </marker>
        </defs>

        <!-- 1. DATA HRIS -->
        <rect x="20" y="34" width="218" height="206" rx="12" fill="#0f172a" stroke="#38bdf8" stroke-width="1.6"/>
        <rect x="20" y="34" width="218" height="6" rx="3" fill="#38bdf8"/>
        <text x="36" y="62" fill="#38bdf8" font-size="11.5" font-weight="700" letter-spacing="0.5">1. DATA HRIS</text>
        <text x="36" y="84" fill="#f8fafc" font-size="15" font-weight="700">Sumber Data Internal</text>
        <text x="36" y="112" fill="#cbd5e1" font-size="12">- Core HR (Profil, Jabatan)</text>
        <text x="36" y="134" fill="#cbd5e1" font-size="12">- Payroll (Gaji &amp; Lembur)</text>
        <text x="36" y="156" fill="#cbd5e1" font-size="12">- Absensi &amp; Jarak Rumah</text>
        <text x="36" y="178" fill="#cbd5e1" font-size="12">- Survei Kepuasan &amp; WLB</text>
        <rect x="34" y="198" width="190" height="26" rx="6" fill="#172554" stroke="#1d4ed8" stroke-width="1"/>
        <text x="129" y="215" fill="#93c5fd" font-size="11.5" font-weight="700" text-anchor="middle">30 Fitur Aktif Karyawan</text>

        <!-- Arrow 1 -> 2 -->
        <line x1="238" y1="137" x2="284" y2="137" stroke="#60a5fa" stroke-width="2.2" marker-end="url(#arrow-blue)"/>
        <text x="260" y="126" fill="#94a3b8" font-size="10.5" text-anchor="middle">Extract</text>

        <!-- 2. API / MODEL SERVICE -->
        <rect x="290" y="20" width="414" height="232" rx="12" fill="#111c33" stroke="#818cf8" stroke-width="1.8"/>
        <rect x="290" y="20" width="414" height="6" rx="3" fill="#818cf8"/>
        <text x="308" y="47" fill="#a5b4fc" font-size="11.5" font-weight="700" letter-spacing="0.5">2. API / MODEL SERVICE (FASTAPI / STREAMLIT)</text>
        <text x="308" y="66" fill="#cbd5e1" font-size="11.8">Batch Scoring Bulanan &amp; Prediksi Real-Time On-Demand</text>

        <!-- Nested Reusable Pipeline (.joblib) -->
        <rect x="306" y="79" width="382" height="158" rx="10" fill="#0f172a" stroke="#c084fc" stroke-width="1.5" stroke-dasharray="6 3"/>
        <text x="320" y="100" fill="#d8b4fe" font-size="11" font-weight="700">Pipeline: final_model.joblib + hr_prep.py</text>
        <rect x="588" y="86" width="88" height="19" rx="4" fill="#3b0764" stroke="#a855f7" stroke-width="0.9"/>
        <text x="632" y="99" fill="#e9d5ff" font-size="9.2" font-weight="700" text-anchor="middle">DIPAKAI ULANG</text>

        <rect x="320" y="112" width="354" height="31" rx="6" fill="#1e293b"/>
        <text x="331" y="131" fill="#e2e8f0" font-size="11.2">a. FeatureEngineer: Drop 4 noise &amp; buat +9 fitur baru</text>

        <rect x="320" y="151" width="354" height="31" rx="6" fill="#1e293b"/>
        <text x="331" y="170" fill="#e2e8f0" font-size="11.2">b. ColumnTransformer: StandardScaler + OneHotEncoder</text>

        <rect x="320" y="190" width="354" height="33" rx="6" fill="#312e81" stroke="#6366f1" stroke-width="1"/>
        <text x="331" y="210" fill="#f8fafc" font-size="11.2" font-weight="700">c. Logistic Regression (balanced) -&gt; Skor &amp; Th F2 0,574</text>

        <!-- Branched Arrows 2 -> 3A & 3B -->
        <line x1="704" y1="137" x2="738" y2="137" stroke="#60a5fa" stroke-width="2.2"/>
        <path d="M 738 137 L 738 80 L 774 80" fill="none" stroke="#60a5fa" stroke-width="2.2" marker-end="url(#arrow-blue)"/>
        <path d="M 738 137 L 738 192 L 774 192" fill="none" stroke="#60a5fa" stroke-width="2.2" marker-end="url(#arrow-blue)"/>

        <!-- 3A. DASHBOARD HR -->
        <rect x="780" y="30" width="318" height="100" rx="10" fill="#0f172a" stroke="#f59e0b" stroke-width="1.6"/>
        <rect x="780" y="30" width="318" height="5" rx="2.5" fill="#f59e0b"/>
        <text x="796" y="54" fill="#fbbf24" font-size="11.2" font-weight="700" letter-spacing="0.4">3A. DASHBOARD HR (STREAMLIT)</text>
        <text x="796" y="75" fill="#f1f5f9" font-size="12.2" font-weight="600">Daftar pantau prioritas karyawan berisiko</text>
        <text x="796" y="95" fill="#cbd5e1" font-size="11.2">Penjelasan faktor (SHAP) &amp; Simulasi What-If</text>
        <text x="796" y="114" fill="#94a3b8" font-size="11">Rekomendasi tindakan retensi per individu</text>

        <!-- 3B. NOTIFIKASI -->
        <rect x="780" y="142" width="318" height="100" rx="10" fill="#0f172a" stroke="#fb7185" stroke-width="1.6"/>
        <rect x="780" y="142" width="318" height="5" rx="2.5" fill="#fb7185"/>
        <text x="796" y="166" fill="#fda4af" font-size="11" font-weight="700" letter-spacing="0.4">3B. NOTIFIKASI OTOMATIS (EMAIL / SLACK)</text>
        <text x="796" y="187" fill="#f1f5f9" font-size="12.2" font-weight="600">Alert dini ke HRBP &amp; Manajer langsung</text>
        <text x="796" y="207" fill="#cbd5e1" font-size="11.2">Otomatis saat Probabilitas &gt;= 57,4% (Th F2)</text>
        <text x="796" y="226" fill="#94a3b8" font-size="11">Memicu 1-on-1 stay interview &amp; evaluasi lembur</text>

        <!-- Merged Output Flow 3A & 3B -> 4 -->
        <path d="M 1098 80 L 1132 80 L 1132 272 L 940 272 L 940 293" fill="none" stroke="#34d399" stroke-width="2.2" marker-end="url(#arrow-green)"/>
        <line x1="1098" y1="192" x2="1132" y2="192" stroke="#34d399" stroke-width="2.2"/>
        <text x="1032" y="263" fill="#6ee7b7" font-size="11" text-anchor="middle">Log hasil retensi aktual (3-6 bulan)</text>

        <!-- 4. PEMANTAUAN & PEMBARUAN MODEL BERKALA -->
        <rect x="290" y="299" width="808" height="78" rx="10" fill="#0f172a" stroke="#10b981" stroke-width="1.6"/>
        <rect x="290" y="299" width="808" height="5" rx="2.5" fill="#10b981"/>
        <text x="308" y="323" fill="#34d399" font-size="11.5" font-weight="700" letter-spacing="0.5">4. PEMANTAUAN &amp; PEMBARUAN MODEL BERKALA (FEEDBACK LOOP)</text>
        <text x="308" y="345" fill="#f1f5f9" font-size="12.2">Pantau pergeseran data (data drift) &amp; metrik evaluasi (Recall 64% / ROC-AUC 0,813) terhadap retensi aktual</text>
        <text x="308" y="364" fill="#cbd5e1" font-size="11.5">Retraining berkala tiap 6 bulan dengan data terbaru lalu memperbarui artefak final_model.joblib</text>

        <!-- Feedback Loop Arrow 4 -> 2 -->
        <line x1="497" y1="299" x2="497" y2="258" stroke="#34d399" stroke-width="2.2" stroke-dasharray="5 3" marker-end="url(#arrow-green)"/>
        <text x="508" y="282" fill="#6ee7b7" font-size="11" font-weight="600">Update final_model.joblib (Retrain tiap 6 bulan)</text>
      </svg>
    </div>
    """
    components.html(arch_svg, height=405, scrolling=False)

    arch_table = pd.DataFrame(
        [
            {
                "Komponen": "1. Data HRIS (Core HR, Payroll, Survei)",
                "Input / Output": "30 fitur aktif karyawan (gaji, lembur, jabatan, masa kerja, kepuasan)",
                "Jadwal Eksekusi": "Sinkronisasi snapshot tiap akhir bulan",
            },
            {
                "Komponen": "2. API / Model Service (final_model.joblib + hr_prep.py)",
                "Input / Output": "Pipeline .joblib dipakai ulang: Drop 4 noise + 9 fitur baru -> Logistic Regression (Th 0,574)",
                "Jadwal Eksekusi": "Batch bulanan & real-time via FastAPI / Streamlit",
            },
            {
                "Komponen": "3. Dashboard HR & Notifikasi",
                "Input / Output": "Daftar pantau risiko, faktor individu (SHAP), What-If & alert Email/Slack (>= 57,4%)",
                "Jadwal Eksekusi": "Real-time & tindak lanjut mingguan HRBP",
            },
            {
                "Komponen": "4. Pemantauan & Pembaruan Model",
                "Input / Output": "Log hasil retensi aktual -> pantau data drift & Recall/AUC -> update .joblib",
                "Jadwal Eksekusi": "Audit triwulanan & retraining berkala tiap 6 bulan",
            },
        ]
    )
    st.dataframe(arch_table, width="stretch", hide_index=True)

    st.subheader("2. Kalkulator Simulasi Penghematan Biaya (ROI Retensi)")
    with st.container(border=True):
        comp = meta["model_comparison"]
        if active_model_key in comp:
            f2_th = float(comp[active_model_key].get("f2_threshold", 0.50))
            if abs(threshold - f2_th) <= 0.015 and "at_f2" in comp[active_model_key]:
                default_recall = float(comp[active_model_key]["at_f2"]["recall"])
            else:
                sweep = comp[active_model_key]["threshold_sweep"]
                closest = min(sweep, key=lambda s: abs(s["threshold"] - threshold))
                default_recall = float(closest["recall"])
        else:
            default_recall = float(comp[meta["best_model"]]["at_f2"]["recall"])

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            headcount = st.number_input("Jumlah Karyawan", min_value=100, max_value=50000, value=1470, step=50)
        with r2:
            cost_replace = (
                st.number_input(
                    "Biaya Rekrut & Training / Resign (Rp Jt)",
                    min_value=5,
                    max_value=500,
                    value=45,
                    step=5,
                )
                * 1_000_000
            )
        with r3:
            cost_interv = (
                st.number_input(
                    "Biaya Intervensi HR / Orang (Rp Jt)",
                    min_value=1,
                    max_value=50,
                    value=4,
                    step=1,
                )
                * 1_000_000
            )
        with r4:
            ret_rate = st.slider("Keberhasilan Retensi (%)", min_value=10, max_value=80, value=40, step=5)

        roi = calculate_hr_roi(
            headcount=int(headcount),
            attrition_rate_pct=float(meta["dataset_summary"]["attrition_rate_pct"]),
            replacement_cost_idr=float(cost_replace),
            model_recall=default_recall,
            retention_success_pct=float(ret_rate),
            intervention_cost_idr=float(cost_interv),
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Estimasi Resign / Tahun", f"{roi['expected_resign']:.0f} orang")
        m2.metric(f"Terdeteksi Dini (Recall {default_recall:.0%})", f"{roi['detected_resign']:.0f} orang")
        m3.metric("Karyawan Dipertahankan", f"{roi['saved_employees']:.0f} orang")
        m4.metric("Penghematan Bersih / Tahun", f"Rp {roi['net_savings'] / 1_000_000:,.0f} Jt")

    st.subheader("3. Panduan Teknis & Ringkasan Slide 9")
    with st.expander("Kode Python: Reuse Pipeline Orang 2 (hr_prep.py) & Format final_model.joblib (Orang 3)"):
        st.caption(
            "Pipeline `hr_prep.py` + `LogisticRegression` dibungkus menjadi satu file `.joblib` agar langsung dipakai ulang di produksi:"
        )
        st.code(
            """# 1. Bangun pipeline final memakai modul hr_prep.py dari Orang 2
import joblib
from sklearn.linear_model import LogisticRegression
from hr_prep import build_pipeline

final_pipeline = build_pipeline(
    LogisticRegression(C=1, max_iter=3000, random_state=42),
    imbalance="class_weight",
    scale=True,
)
final_pipeline.fit(X_train, y_train)

# 2. Simpan artefak final (format resmi Orang 3 & Orang 4)
joblib.dump(
    {"model": final_pipeline, "threshold": 0.5738, "name": "Logistic Regression (baseline)"},
    "output_model/final_model.joblib",
)
""",
            language="python",
        )

    with st.expander("Detail Arsitektur Teknis (Ringkasan Slide 9 Presentasi)"):
        st.markdown(
            """
            1. **Alur HRIS -> API/Model -> Dashboard HR & Notifikasi:** Data rutin dari Core HR, Payroll, dan survei dikirim ke layanan API/Model (FastAPI/Streamlit) untuk memperbarui daftar pantau dashboard HR serta memicu notifikasi Email/Slack.
            2. **Pipeline `.joblib` Dipakai Ulang:** Modul `hr_prep.py` (buang 4 kolom noise, buat 9 fitur baru, `ColumnTransformer`) dan model final `Logistic Regression` berada di dalam satu `final_model.joblib` sehingga perlakuan data latih dan produksi identik tanpa *data leakage*.
            3. **Threshold Optimal F2 (`57,4%` / `0,5738`):** Dikalibrasi dari prediksi *out-of-fold* Orang 3 untuk memprioritaskan **Recall (`64%`)** agar HR tidak melewatkan karyawan yang akan resign, dengan validasi resign aktual kelompok berisiko tinggi sebesar **`41,7%`** (Orang 4).
            4. **Pemantauan & Pembaruan Model Berkala:** Hasil retensi aktual 3–6 bulan menjadi umpan balik untuk mendeteksi *data drift*, memantau **Recall** & **ROC-AUC**, dan melakukan *retraining* rutin tiap 6 bulan.
            5. **Diagram Mermaid Lengkap:** Tersedia siap salin di file `ARCHITECTURE.md` pada folder proyek.
            """
        )


def on_model_change_callback(optimal_thresholds: dict[str, float]) -> None:
    selected_label = st.session_state.get("sidebar_model_select")
    model_key = MODEL_FILE_MAP.get(selected_label)
    if model_key and model_key in optimal_thresholds:
        st.session_state["hr_threshold"] = round(float(optimal_thresholds[model_key]), 2)


def main() -> None:
    st.set_page_config(
        page_title="HR Attrition Early Warning System",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    if not METADATA_PATH.exists() or not ALL_MODELS_PATH.exists():
        st.error(
            "File model belum tersedia di folder `models/`. "
            "Silakan jalankan `python fetch_dataset.py` lalu `python train_baseline.py` terlebih dahulu."
        )
        return

    models_dict, meta = load_cached_models(
        METADATA_PATH.stat().st_mtime,
        ALL_MODELS_PATH.stat().st_mtime,
    )
    init_session_defaults(meta["defaults"], meta["feature_columns"])
    optimal_thresholds: dict[str, float] = meta.get(
        "optimal_thresholds",
        {k: 0.50 for k in MODEL_FILE_MAP.values()},
    )
    if "hr_threshold" not in st.session_state:
        st.session_state["hr_threshold"] = round(
            float(optimal_thresholds.get(meta["best_model"], 0.57)), 2
        )

    st.title("Sistem Prediksi Risiko Resign & Intervensi HR")
    st.caption(
        "Dataset: IBM HR Analytics (1.470 karyawan, 30 fitur aktif + 9 fitur rekayasa Orang 2) | "
        "Model Final Orang 3: Logistic Regression (baseline) | Deployment Orang 5"
    )

    st.markdown(
        """
        <div class="step-guide-box">
            <b>Panduan Cepat (3 Langkah Uji Coba):</b>
            &nbsp;<b>1.</b> Klik salah satu <b>Skenario Contoh</b> (atau ubah profil di kolom kiri) &rarr;
            <b>2.</b> Cek <b>Skor Risiko &amp; Grafik Penyebab Utama</b> di kolom kanan &rarr;
            <b>3.</b> Lihat <b>Prioritas Tindakan HR &amp; Simulasi What-If</b> di bagian bawah.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Pengaturan Utama")
        model_choice = st.selectbox(
            "Model Prediksi",
            options=list(MODEL_FILE_MAP.keys()),
            index=0,
            key="sidebar_model_select",
            on_change=on_model_change_callback,
            args=(optimal_thresholds,),
        )

        selected_key = MODEL_FILE_MAP[model_choice]
        opt_th = float(optimal_thresholds.get(selected_key, 0.50))

        threshold = st.slider(
            "Ambang Batas (Threshold) HR",
            min_value=0.10,
            max_value=0.85,
            step=0.01,
            key="hr_threshold",
            help=(
                "Otomatis disetel ke Threshold Optimal F2 hasil tuning Orang 3 saat berganti model. "
                "Threshold lebih rendah meningkatkan Recall."
            ),
        )
        st.caption(f"Threshold Optimal F2 model ini (Orang 3): **{opt_th:.4f}**")

        if threshold < opt_th - 0.05:
            st.info(f"Threshold **{threshold:.2f}**: Sensitivitas Tinggi (Prioritas Recall Maksimal).")
        elif abs(threshold - opt_th) <= 0.05:
            st.success(f"Threshold **{threshold:.2f}**: Optimal F2 (Rekomendasi Tuning Orang 3).")
        else:
            st.warning(f"Threshold **{threshold:.2f}**: Konservatif (Hanya risiko paling tinggi yang ditandai).")

        with st.expander("Upload Model Final Tim (.joblib / .pkl)"):
            uploaded_model_file = st.file_uploader(
                "Unggah Pipeline / final_model.joblib (Orang 3)",
                type=["joblib", "pkl"],
                help="Mendukung format scikit-learn Pipeline maupun dict {'model', 'threshold', 'name'} dari Colab Orang 3.",
            )

        with st.expander("Info Dataset & Kontrak Pipeline"):
            ds = meta["dataset_summary"]
            st.markdown(
                f"- Total baris: `{ds['total_rows']}` karyawan\n"
                f"- Rasio resign: `{ds['attrition_rate_pct']}%` (`{ds['attrition_yes']}` Yes)\n"
                f"- Fitur asli aktif: `{ds['active_features']}` kolom\n"
                f"- Fitur rekayasa Orang 2: `{ds.get('engineered_features_count', 9)}` fitur baru (`hr_prep.py`)\n"
                f"- Model Final Orang 3: `{meta['best_model']}`"
            )

        if uploaded_model_file is not None:
            try:
                active_pipeline, custom_name, custom_th = load_uploaded_model(uploaded_model_file)
                active_model_key = custom_name if custom_name in meta["model_comparison"] else "Custom"
                label_suffix = f"{custom_name}" if custom_name else uploaded_model_file.name
                active_model_label = f"Custom ({label_suffix})"
                if custom_th is not None:
                    st.info(f"Model `{label_suffix}` dimuat (threshold F2 file: {float(custom_th):.4f}).")
                else:
                    st.success(f"Model kustom aktif: {uploaded_model_file.name}")
            except Exception as exc:
                st.error(f"Gagal memuat model kustom: {exc}")
                active_model_key = selected_key
                active_pipeline = models_dict[active_model_key]
                active_model_label = model_choice
        else:
            active_model_key = selected_key
            active_pipeline = models_dict[active_model_key]
            active_model_label = model_choice

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Prediksi & Solusi HR",
            "2. Evaluasi Model & Insight Bisnis",
            "3. Arsitektur HRIS & ROI Bisnis",
        ]
    )

    with tab1:
        render_tab_prediction(active_pipeline, active_model_label, meta, threshold)
    with tab2:
        render_tab_evaluation(meta)
    with tab3:
        render_tab_architecture(meta, active_model_key, threshold)


if __name__ == "__main__":
    main()
