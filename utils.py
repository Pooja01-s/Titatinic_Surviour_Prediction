"""
utils.py
Shared helper functions used by both train_model.py and app.py.
Keeping feature engineering in one place guarantees training and
inference always transform data the exact same way.
"""

import pickle
import pandas as pd

MODEL_PATH = "models/model.pkl"

RAW_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Name"]

NUMERIC_FEATURES = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked", "IsAlone", "Title"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def extract_title(name: str) -> str:
    """Pull an honorific (Mr, Mrs, Miss, Master, Rare) out of a passenger name."""
    if not isinstance(name, str):
        return "Rare"
    title = name.split(",")[-1].split(".")[0].strip()
    title = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(title, title)
    if title not in {"Mr", "Mrs", "Miss", "Master"}:
        title = "Rare"
    return title


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Take a raw dataframe containing at least:
    Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, Name
    and return a dataframe with the engineered columns the model expects.
    """
    df = df.copy()

    if "Name" in df.columns:
        df["Title"] = df["Name"].apply(extract_title)
    elif "Title" not in df.columns:
        df["Title"] = "Rare"

    df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Fill common gaps so a single messy row doesn't blow up the pipeline
    df["Age"] = df["Age"].fillna(df["Age"].median() if df["Age"].notna().any() else 28)
    df["Fare"] = df["Fare"].fillna(df["Fare"].median() if df["Fare"].notna().any() else 14.45)
    df["Embarked"] = df["Embarked"].fillna("S")

    return df[MODEL_FEATURES]


def load_model(path: str = MODEL_PATH):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["preprocessor"], bundle["model"]


def predict_survival(df_raw: pd.DataFrame, preprocessor, model) -> pd.DataFrame:
    """
    df_raw: dataframe with raw passenger columns (Pclass, Sex, Age, SibSp,
    Parch, Fare, Embarked, Name).
    Returns df_raw with two new columns: Prediction, SurvivalProbability.
    """
    features = engineer_features(df_raw)
    transformed = preprocessor.transform(features)
    preds = model.predict(transformed)
    probs = model.predict_proba(transformed)[:, 1]

    out = df_raw.copy()
    out["Prediction"] = ["Survived" if p == 1 else "Did Not Survive" for p in preds]
    out["SurvivalProbability"] = (probs * 100).round(2)
    return out
