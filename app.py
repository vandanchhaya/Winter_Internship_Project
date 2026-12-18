import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sleep Hours Predictor",
    page_icon="🛌",
    layout="wide",
)

# Look for the CSV next to app.py first, then fall back to the original Downloads path
_HERE = Path(__file__).parent
_LOCAL = _HERE / "student_health_yrbs2023.csv"
_FALLBACK = Path(r"C:\Users\Admin\Downloads\archive\student-health-yrbs2023-r1\data\student_health_yrbs2023.csv")
DATA_PATH = str(_LOCAL if _LOCAL.exists() else _FALLBACK)

TARGET = "q85_school_night_sleep_hours"

# Columns to drop: label equivalents of target, survey metadata, derived/binary
DROP_COLS = [
    "record_number",
    "survey_weight",
    "stratum",
    "psu",
    "q85_school_night_sleep_hours_label",   # label version of target
    "qn85_sleep_8_or_more_hours",           # derived from target
    # label columns (string duplicates of numeric codes)
    "q80_social_media_frequency_label",
    "q84_poor_mental_health_frequency_label",
    "q87_self_reported_grades_label",
    "race_ethnicity",                        # mixed text, covered by q4/q5
]

SLEEP_LABELS = {
    1: "≤4 hours",
    2: "5 hours",
    3: "6 hours",
    4: "7 hours",
    5: "8 hours",
    6: "9 hours",
    7: "≥10 hours",
}

FEATURE_FRIENDLY = {
    "q80_social_media_frequency":           "Social media frequency",
    "q84_poor_mental_health_frequency":     "Poor mental health days (past 30)",
    "q87_self_reported_grades":             "Self-reported grades",
    "qn80_social_media_several_times_a_day_or_more": "Social media ≥ several times/day",
    "qn84_poor_mental_health_most_of_the_time_or_always": "Poor mental health most/always",
    "qn87_grades_mostly_a_or_b":            "Grades mostly A or B",
    "q1_age":                               "Age",
    "q2_sex":                               "Sex (1=Female, 2=Male)",
    "q3_grade_level":                       "Grade level",
    "q4_hispanic_or_latino":                "Hispanic or Latino",
    "q5_race_selected":                     "Race selected",
    "q76_days_active_60_minutes":           "Days active ≥60 min (past 7)",
    "q77_pe_class_days":                    "PE class days (past 7)",
    "q78_sports_teams":                     "Sports teams played on",
    "q97_muscle_strengthening_days":        "Muscle strengthening days (past 7)",
    "q75_breakfast_days":                   "Breakfast days (past 7)",
    "q69_fruit_frequency":                  "Fruit frequency (per day)",
    "q70_green_salad_frequency":            "Green salad frequency (per day)",
    "q74_soda_frequency":                   "Soda/pop frequency (per day)",
    "q96_plain_water_frequency":            "Plain water glasses/day",
    "q24_bullied_at_school":                "Bullied at school (past 12 mo)",
    "q25_electronically_bullied":           "Electronically bullied (past 12 mo)",
    "q103_feel_close_to_people_at_school":  "Feel close to people at school",
    "q86_usual_sleeping_place":             "Usual sleeping place",
}


# ── Data loading & preprocessing ─────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and preprocessing data…")
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    feature_cols = [c for c in df.columns if c != TARGET]

    # Convert everything to numeric first
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop columns where ALL values are NaN (median would also be NaN)
    all_nan_cols = [col for col in feature_cols if df[col].isna().all()]
    df = df.drop(columns=all_nan_cols)
    feature_cols = [c for c in feature_cols if c not in all_nan_cols]

    # Fill NaN with median; use 0 if median itself is still NaN (nearly-empty cols)
    for col in feature_cols:
        med = df[col].median()
        fill_val = 0.0 if (pd.isna(med) or np.isnan(med)) else med
        df[col] = df[col].fillna(fill_val)

    # Final safety: replace any remaining NaN/inf with 0
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    return df, feature_cols


# ── Model training ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training model…")
def train_model(model_name: str, _df: pd.DataFrame, feature_cols: list):
    X = _df[feature_cols]
    y = _df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    elif model_name == "Gradient Boosting":
        clf = GradientBoostingClassifier(n_estimators=150, random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs", multi_class="auto")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))

    return clf, X_train, X_test, y_train, y_test, y_pred, acc, report, cm, feature_cols


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.selectbox(
    "Classifier",
    ["Random Forest", "Gradient Boosting", "Logistic Regression"],
)
show_metrics = st.sidebar.checkbox("Show model metrics", value=True)
show_importance = st.sidebar.checkbox("Show feature importance", value=True)

# ── Load data ─────────────────────────────────────────────────────────────────
try:
    df, feature_cols = load_data()
except FileNotFoundError:
    st.error(
        f"❌ Could not find the data file at:\n\n`{DATA_PATH}`\n\n"
        "Please update `DATA_PATH` in `app.py` to point to your CSV file."
    )
    st.stop()

# ── Train model ───────────────────────────────────────────────────────────────
clf, X_train, X_test, y_train, y_test, y_pred, acc, report, cm, feat_cols = train_model(
    model_choice, df, feature_cols
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🛌 School Night Sleep Hours Predictor")
st.caption("YRBS 2023 Student Health Survey · target: `q85_school_night_sleep_hours`")

col_info1, col_info2, col_info3 = st.columns(3)
col_info1.metric("Dataset rows", f"{len(df):,}")
col_info2.metric("Features used", len(feature_cols))
col_info3.metric(f"{model_choice} accuracy", f"{acc:.1%}")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_predict, tab_metrics, tab_data = st.tabs(["🔮 Predict", "📊 Model Metrics", "📋 Dataset"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader("Enter Student Information")
    st.markdown("Adjust the sliders/selectors below, then click **Predict**.")

    input_vals = {}
    num_cols = 3
    col_widgets = st.columns(num_cols)

    def _safe_int(val, fallback=0):
        try:
            v = float(val)
            if pd.isna(v) or np.isnan(v) or np.isinf(v):
                return fallback
            return int(v)
        except (TypeError, ValueError):
            return fallback

    feature_stats = {}
    for col in feature_cols:
        col_min  = _safe_int(df[col].min(),    fallback=0)
        col_max  = _safe_int(df[col].max(),    fallback=1)
        col_med  = _safe_int(df[col].median(), fallback=0)
        # Guarantee min < max (slider requires min_value < max_value)
        if col_max <= col_min:
            col_max = col_min + 1
        # Clamp median inside [min, max]
        col_med = max(col_min, min(col_med, col_max))
        feature_stats[col] = {"min": col_min, "max": col_max, "median": col_med}

    for i, col in enumerate(feature_cols):
        label = FEATURE_FRIENDLY.get(col, col.replace("_", " ").title())
        stats = feature_stats[col]
        with col_widgets[i % num_cols]:
            if stats["max"] - stats["min"] <= 10:
                input_vals[col] = st.selectbox(
                    label,
                    options=list(range(stats["min"], stats["max"] + 1)),
                    index=min(stats["median"] - stats["min"], stats["max"] - stats["min"]),
                    key=f"input_{col}",
                )
            else:
                input_vals[col] = st.slider(
                    label,
                    min_value=stats["min"],
                    max_value=stats["max"],
                    value=stats["median"],
                    key=f"input_{col}",
                )

    st.divider()
    if st.button("🔮 Predict Sleep Hours", use_container_width=True, type="primary"):
        input_df = pd.DataFrame([input_vals])[feature_cols]
        pred_class = clf.predict(input_df)[0]
        pred_proba = clf.predict_proba(input_df)[0]
        classes = clf.classes_

        pred_label = SLEEP_LABELS.get(pred_class, str(pred_class))

        st.success(f"### Predicted: **{pred_label}** per school night")

        prob_df = pd.DataFrame(
            {
                "Sleep Category": [SLEEP_LABELS.get(c, str(c)) for c in classes],
                "Probability": pred_proba,
            }
        ).sort_values("Sleep Category")

        fig_prob, ax_prob = plt.subplots(figsize=(8, 3))
        ax_prob.barh(
            prob_df["Sleep Category"],
            prob_df["Probability"],
            color=["#3b82d4" if SLEEP_LABELS.get(c, str(c)) == pred_label else "#e5e7eb" for c in classes],
        )
        ax_prob.set_xlabel("Probability")
        ax_prob.set_xlim(0, 1)
        ax_prob.set_title("Prediction Probability by Sleep Category")
        fig_prob.tight_layout()
        st.pyplot(fig_prob)
        plt.close(fig_prob)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL METRICS
# ══════════════════════════════════════════════════════════════════════════════
with tab_metrics:
    if show_metrics:
        st.subheader("Classification Report")
        report_df = pd.DataFrame(report).T
        report_df = report_df[[col for col in ["precision", "recall", "f1-score", "support"] if col in report_df.columns]]
        report_df.index = [SLEEP_LABELS.get(int(r), r) if r.replace(".", "").isdigit() else r for r in report_df.index]
        st.dataframe(report_df.style.format("{:.2f}", na_rep=""), use_container_width=True)

    st.divider()
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
    tick_labels = [SLEEP_LABELS.get(c, str(c)) for c in sorted(df[TARGET].unique())]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=tick_labels)
    disp.plot(ax=ax_cm, colorbar=True, cmap="Blues", xticks_rotation=45)
    ax_cm.set_title(f"{model_choice} — Confusion Matrix (test set)")
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    if show_importance and hasattr(clf, "feature_importances_"):
        st.divider()
        st.subheader("Feature Importance")
        importances = pd.Series(clf.feature_importances_, index=feat_cols)
        importances = importances.sort_values(ascending=True).tail(20)
        importances.index = [FEATURE_FRIENDLY.get(i, i.replace("_", " ").title()) for i in importances.index]

        fig_imp, ax_imp = plt.subplots(figsize=(8, 6))
        importances.plot.barh(ax=ax_imp, color="#3b82d4")
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("Top 20 Feature Importances")
        fig_imp.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DATASET
# ══════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.subheader("Preprocessed Dataset Preview")
    st.dataframe(df.head(200), use_container_width=True)

    st.divider()
    st.subheader("Target Distribution")
    target_counts = df[TARGET].value_counts().sort_index()
    target_counts.index = [SLEEP_LABELS.get(i, str(i)) for i in target_counts.index]

    fig_dist, ax_dist = plt.subplots(figsize=(8, 4))
    target_counts.plot.bar(ax=ax_dist, color="#3b82d4", edgecolor="white")
    ax_dist.set_xlabel("Sleep Hours Category")
    ax_dist.set_ylabel("Count")
    ax_dist.set_title("Distribution of School Night Sleep Hours")
    ax_dist.tick_params(axis="x", rotation=30)
    fig_dist.tight_layout()
    st.pyplot(fig_dist)
    plt.close(fig_dist)
