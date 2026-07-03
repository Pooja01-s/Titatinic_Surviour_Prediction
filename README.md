# 🚢 Titanic Survival Prediction

A Streamlit app that predicts whether a passenger would have survived the
RMS Titanic disaster, using a Random Forest model trained on the original
891-passenger manifest — with an EDA dashboard, single-passenger prediction,
and CSV batch prediction.

![banner](images/banner.png)

## Project structure

```
Titanic-Streamlit/
│
├── app.py                       # Streamlit app (Home / Dashboard / Prediction / Batch Prediction)
├── train_model.py               # Trains the model, saves models/model.pkl
├── utils.py                     # Shared feature engineering + prediction helpers
├── requirements.txt
├── README.md
├── .gitignore
├── Titanic_Dataset.csv          # Training data (891 rows)
├── model.pkl                    # Copy of the trained model (root, for convenience)
│
├── images/
│   └── banner.png               # App banner
├── assets/
│   └── style.css                 # Custom Streamlit theme
├── notebooks/
│   └── Titanic_EDA.ipynb        # Exploratory data analysis, executed with outputs
├── screenshots/
│   ├── home.png
│   ├── dashboard.png
│   ├── prediction.png
│   └── batch_prediction.png
└── models/
    └── model.pkl                # Canonical model artifact — this is what app.py loads
```

> **Note on the two `model.pkl` files:** `models/model.pkl` is the one
> `app.py` actually loads (see `MODEL_PATH` in `utils.py`). The copy at the
> project root exists to match the requested structure, but if you retrain
> the model, only `models/model.pkl` needs to be current — feel free to drop
> the root copy if it feels redundant.

> **Note on `screenshots/`:** I couldn't capture live screenshots of the
> running app from this environment. There's a placeholder note in that
> folder with 2-minute instructions for filling them in yourself after you
> run the app locally.

## How the model works

**Features:**
- Raw: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
- Engineered (in `utils.py`, shared by training and inference):
  - `FamilySize` = SibSp + Parch + 1
  - `IsAlone` = 1 if FamilySize == 1 else 0
  - `Title` extracted from `Name` (Mr / Mrs / Miss / Master / Rare)

**Pipeline:** median/most-frequent imputation → scaling (numeric) / one-hot
encoding (categorical) → `RandomForestClassifier` (300 trees, max_depth 6).

**Test accuracy:** ~82.7% on a held-out 20% split.

The fitted preprocessor and classifier are bundled together into a single
`model.pkl` (a dict with `"preprocessor"` and `"model"` keys), so there's
only one artifact to load at inference time.

## Running locally

```bash
pip install -r requirements.txt
python train_model.py        # only needed if you change the data or features
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## App pages

- **Home** — project overview and headline stats
- **Dashboard** — survival rate by class/sex, age distribution, fare vs.
  survival, correlation patterns
- **Prediction** — fill in one passenger's details, get an instant
  survived/did-not-survive verdict with a probability
- **Batch Prediction** — upload a CSV with columns `Pclass, Sex, Age, SibSp,
  Parch, Fare, Embarked` (and optionally `Name`), get predictions for every
  row, downloadable as CSV

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**.
3. Connect the repo, select the branch, and set the main file path to `app.py`.
4. Deploy — Streamlit Cloud installs `requirements.txt` automatically.

## The notebook

`notebooks/Titanic_EDA.ipynb` contains the exploratory analysis that
motivated the feature engineering choices (family size, title extraction,
etc.) — it's already executed with all charts and output saved, so it
renders on GitHub without needing to be re-run. To re-run it yourself:

```bash
pip install jupyter ipykernel
jupyter notebook notebooks/Titanic_EDA.ipynb
```

## Retraining on new data

Replace `Titanic_Dataset.csv` and re-run `python train_model.py` — it
overwrites `models/model.pkl` with a newly fitted preprocessor + classifier.
