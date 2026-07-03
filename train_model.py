"""
train_model.py
Trains a survival prediction model on the Titanic dataset and saves a single
bundled artifact to models/model.pkl containing both the fitted
preprocessor and the classifier.

Run: python train_model.py
"""

import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from utils import engineer_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES, MODEL_PATH

DATA_PATH = "Titanic-Streamlit\Titanic_Dataset.csv"


def main():
    df = pd.read_csv(DATA_PATH)

    X = engineer_features(df)
    y = df["Survived"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train_t, y_train)

    y_pred = model.predict(X_test_t)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    bundle = {"preprocessor": preprocessor, "model": model}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved bundled model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
