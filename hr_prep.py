import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

DROP_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
TARGET = "Attrition"


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Membuang kolom tidak relevan + membuat fitur baru.
    Hanya memakai nilai di baris itu sendiri (tanpa statistik dataset) -> aman dari leakage.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X = X.drop(columns=[c for c in DROP_COLS + [TARGET, "Resign"] if c in X.columns])
        X["TenureRatio"] = X["YearsAtCompany"] / (X["TotalWorkingYears"] + 1)
        X["RoleTenureRatio"] = X["YearsInCurrentRole"] / (X["YearsAtCompany"] + 1)
        X["PromotionGap"] = X["YearsSinceLastPromotion"] / (X["YearsAtCompany"] + 1)
        X["AvgYearsPerCompany"] = X["TotalWorkingYears"] / (X["NumCompaniesWorked"] + 1)
        X["IncomePerLevel"] = X["MonthlyIncome"] / X["JobLevel"]
        X["LogIncome"] = np.log1p(X["MonthlyIncome"])
        X["SatisfactionMean"] = X[
            [
                "JobSatisfaction",
                "EnvironmentSatisfaction",
                "RelationshipSatisfaction",
                "WorkLifeBalance",
                "JobInvolvement",
            ]
        ].mean(axis=1)
        X["OT_Level1"] = ((X["OverTime"] == "Yes") & (X["JobLevel"] == 1)).astype(int)
        X["OT_Single"] = ((X["OverTime"] == "Yes") & (X["MaritalStatus"] == "Single")).astype(int)
        return X


CAT_COLS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]
ORDINAL_COLS = [
    "Education",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "WorkLifeBalance",
]
NUM_COLS = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "HourlyRate",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "TenureRatio",
    "RoleTenureRatio",
    "PromotionGap",
    "AvgYearsPerCompany",
    "IncomePerLevel",
    "LogIncome",
    "SatisfactionMean",
    "OT_Level1",
    "OT_Single",
]


def build_preprocessor(scale=True):
    """scale=True untuk Logistic Regression / KNN / Naive Bayes; scale=False untuk model pohon."""
    num_tf = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", num_tf, NUM_COLS + ORDINAL_COLS),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model, imbalance="none", scale=True, random_state=42):
    """imbalance: 'none' | 'class_weight' | 'smote'
    - 'class_weight': atur sendiri di model (class_weight='balanced' / scale_pos_weight)
    - 'smote'       : SMOTE hanya dijalankan pada data latih (aman di dalam cross-validation)
    """
    steps = [("fe", FeatureEngineer()), ("prep", build_preprocessor(scale))]
    if imbalance == "class_weight":
        if "class_weight" in model.get_params():
            model.set_params(class_weight="balanced")
        else:
            raise ValueError("Model ini tidak punya class_weight; atur scale_pos_weight manual.")
    if imbalance == "smote":
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        steps += [("smote", SMOTE(random_state=random_state)), ("model", model)]
        return ImbPipeline(steps)
    steps.append(("model", model))
    return Pipeline(steps)
