"""
app.py
Streamlit app for the Titanic Survival Prediction project.

Pages (via sidebar):
  - Home              : project intro + key stats
  - Dashboard          : EDA visualizations over the training dataset
  - Prediction         : single-passenger form -> survival prediction
  - Batch Prediction   : upload a CSV of passengers -> predictions for all
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from utils import load_model, predict_survival, MODEL_PATH

# ----------------------------------------------------------------
# Theme: clean, professional, light
# ----------------------------------------------------------------
NAVY = "#1B3A57"
STEEL_BLUE = "#2E6E9E"
GOOD = "#1E7A46"
RUST = "#B23A2E"
BG = "#FFFFFF"
CARD_BG = "#F7F9FB"
BORDER = "#E1E5EA"
TEXT = "#1F2937"
MUTED = "#5B6673"

sns.set_theme(style="whitegrid", rc={
    "axes.facecolor": BG,
    "figure.facecolor": BG,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "grid.color": "#EDF0F3",
})

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide",
)

APP_CSS = f"""
<style>
.stApp {{
    background-color: {BG};
}}

section[data-testid="stSidebar"] {{
    background-color: {CARD_BG};
    border-right: 1px solid {BORDER};
}}

h1, h2, h3 {{
    color: {NAVY} !important;
    font-family: 'Georgia', 'Segoe UI', sans-serif;
}}

p, span, label, div, .stMarkdown {{
    color: {TEXT};
}}

.stCaption, [data-testid="stCaptionContainer"] {{
    color: {MUTED} !important;
}}

/* Header banner */
.app-header {{
    background: linear-gradient(135deg, {NAVY} 0%, {STEEL_BLUE} 100%);
    border-radius: 8px;
    padding: 2.2rem 2rem;
    margin-bottom: 1.5rem;
    color: #FFFFFF;
}}
.app-header .eyebrow {{
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.8rem;
    color: #CBD9E6;
    margin-bottom: 0.4rem;
}}
.app-header h1 {{
    color: #FFFFFF !important;
    margin: 0 0 0.3rem;
    font-size: 2.1rem;
}}
.app-header p {{
    color: #E4ECF3;
    margin: 0;
    font-size: 1.05rem;
}}

/* Card containers */
.info-card {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}}
.info-card h3 {{ margin-top: 0; }}
.info-card ul {{ margin-bottom: 0; }}

/* Verdict banner after prediction */
.verdict-banner {{
    border-radius: 8px;
    padding: 1.1rem 1.4rem;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 600;
    margin: 1rem 0;
    border: 1px solid;
}}
.verdict-survived {{
    background: #EAF6EE;
    border-color: {GOOD};
    color: {GOOD};
}}
.verdict-lost {{
    background: #FBEAE8;
    border-color: {RUST};
    color: {RUST};
}}

/* Buttons */
.stButton > button, .stFormSubmitButton > button {{
    background-color: {NAVY};
    color: #FFFFFF;
    border: 1px solid {NAVY};
    border-radius: 6px;
    font-weight: 600;
}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{
    background-color: {STEEL_BLUE};
    border-color: {STEEL_BLUE};
    color: #FFFFFF;
}}

/* Metrics */
div[data-testid="stMetric"] {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
}}
div[data-testid="stMetricLabel"] {{ color: {MUTED} !important; }}
div[data-testid="stMetricValue"] {{ color: {NAVY} !important; }}

/* File uploader */
section[data-testid="stFileUploaderDropzone"] {{
    background: {CARD_BG};
    border: 1px dashed {STEEL_BLUE};
}}

/* Dataframes */
[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
</style>
"""


def load_css():
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_header(title: str, subtitle: str, eyebrow: str = "Titanic Survival Prediction"):
    st.markdown(f"""
<div class="app-header">
  <div class="eyebrow">{eyebrow}</div>
  <h1>{title}</h1>
  <p>{subtitle}</p>
</div>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset():
    return pd.read_csv("Titanic_Dataset.csv")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


load_css()

st.sidebar.markdown(f"### ⚓ Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Dashboard", "Prediction", "Batch Prediction"],
    label_visibility="collapsed",
)

df = load_dataset()

# ----------------------------------------------------------------
# HOME
# ----------------------------------------------------------------
if page == "Home":
    render_header(
        "Passenger Manifest",
        "Predicting survival outcomes from the RMS Titanic passenger manifest.",
    )

    st.markdown("""
<div class="info-card">
<h3>About this project</h3>
<p>This app predicts whether a passenger would have survived the RMS Titanic
disaster, using a Random Forest classifier trained on the original
891-passenger manifest.</p>
<p><b>Pages:</b></p>
<ul>
<li><b>Dashboard</b> — explore survival patterns by class, sex, age, and fare</li>
<li><b>Prediction</b> — enter one passenger's details and get an instant prediction</li>
<li><b>Batch Prediction</b> — upload a CSV of multiple passengers and get predictions for all of them at once</li>
</ul>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Passengers in training data", len(df))
    c2.metric("Overall survival rate", f"{df['Survived'].mean() * 100:.1f}%")
    c3.metric("Model test accuracy", "82.7%")

# ----------------------------------------------------------------
# DASHBOARD
# ----------------------------------------------------------------
elif page == "Dashboard":
    render_header(
        "Exploratory Dashboard",
        "Survival patterns across the 891 passengers in the training data.",
        eyebrow="Analysis",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Survival by Passenger Class")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        rate = df.groupby("Pclass")["Survived"].mean() * 100
        ax.bar(rate.index.astype(str), rate.values, color=STEEL_BLUE)
        ax.set_xlabel("Pclass")
        ax.set_ylabel("Survival rate (%)")
        fig.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Survival by Sex")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        rate = df.groupby("Sex")["Survived"].mean() * 100
        ax.bar(rate.index, rate.values, color=[GOOD, RUST])
        ax.set_ylabel("Survival rate (%)")
        fig.tight_layout()
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Age Distribution: Survived vs Not")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.kdeplot(data=df[df["Survived"] == 1], x="Age", fill=True,
                    color=GOOD, alpha=0.45, label="Survived", ax=ax)
        sns.kdeplot(data=df[df["Survived"] == 0], x="Age", fill=True,
                    color=RUST, alpha=0.35, label="Did not survive", ax=ax)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    with col4:
        st.subheader("Fare vs Survival")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        plot_df = df.copy()
        plot_df["Outcome"] = plot_df["Survived"].map({0: "Did not survive", 1: "Survived"})
        sns.boxplot(
            data=plot_df, x="Outcome", y="Fare", hue="Outcome",
            palette={"Did not survive": RUST, "Survived": GOOD},
            legend=False, ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylim(0, 300)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Raw data sample")
    st.dataframe(df.head(20), use_container_width=True)

# ----------------------------------------------------------------
# PREDICTION (single passenger)
# ----------------------------------------------------------------
elif page == "Prediction":
    render_header(
        "Single Passenger Prediction",
        "Enter a passenger's details to get an instant survival prediction.",
        eyebrow="Prediction",
    )

    preprocessor, model = get_model()

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            pclass = st.selectbox("Passenger Class", [1, 2, 3], index=1)
            name = st.text_input(
                "Name (used to detect title, e.g. 'Smith, Mr. John')",
                value="Smith, Mr. John",
            )
            sex = st.selectbox("Sex", ["male", "female"])
            age = st.slider("Age", 0, 100, 29)
        with c2:
            sibsp = st.number_input("Siblings / Spouses aboard", 0, 10, 0)
            parch = st.number_input("Parents / Children aboard", 0, 10, 0)
            fare = st.number_input("Fare paid (£)", 0.0, 600.0, 32.20)
            embarked = st.selectbox(
                "Port of Embarkation", ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"
                }[x],
            )

        submitted = st.form_submit_button("Predict Survival")

    if submitted:
        row = pd.DataFrame([{
            "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
            "Parch": parch, "Fare": fare, "Embarked": embarked, "Name": name,
        }])
        result = predict_survival(row, preprocessor, model)
        survived = result.loc[0, "Prediction"] == "Survived"
        prob = result.loc[0, "SurvivalProbability"]

        css_class = "verdict-survived" if survived else "verdict-lost"
        st.markdown(
            f'<div class="verdict-banner {css_class}">'
            f'{result.loc[0, "Prediction"]} — {prob}% estimated survival likelihood'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.progress(min(int(prob), 100))

# ----------------------------------------------------------------
# BATCH PREDICTION
# ----------------------------------------------------------------
elif page == "Batch Prediction":
    render_header(
        "Batch Prediction",
        "Upload a CSV of passengers to get predictions for all of them at once.",
        eyebrow="Batch",
    )

    st.caption(
        "Required columns: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked. "
        "Name is optional but improves accuracy via title detection."
    )

    uploaded = st.file_uploader("Upload passenger CSV", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            required = {"Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"}
            missing = required - set(batch_df.columns)
            if missing:
                st.error(f"Missing required columns: {', '.join(sorted(missing))}")
            else:
                if "Name" not in batch_df.columns:
                    batch_df["Name"] = ""

                preprocessor, model = get_model()
                results = predict_survival(batch_df, preprocessor, model)

                st.success(f"Predicted survival for {len(results)} passengers.")
                c1, c2 = st.columns(2)
                c1.metric("Predicted survivors",
                          int((results["Prediction"] == "Survived").sum()))
                c2.metric("Predicted non-survivors",
                          int((results["Prediction"] == "Did Not Survive").sum()))

                st.dataframe(results, use_container_width=True)

                csv_bytes = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions as CSV",
                    data=csv_bytes,
                    file_name="titanic_batch_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Could not process file: {e}")