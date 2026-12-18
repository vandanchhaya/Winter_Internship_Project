import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import re
import os

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def parse_price(val: str):
    """₹ 4.45 Lakh  →  445000.0"""
    val = str(val).strip()
    match = re.search(r"[\d,\.]+", val)
    if not match:
        return None
    num = float(match.group().replace(",", ""))
    if "Lakh" in val or "lakh" in val:
        return num * 1_00_000
    if "Crore" in val or "crore" in val:
        return num * 1_00_00_000
    return num


def parse_kms(val: str):
    """22,402 km  →  22402.0"""
    val = str(val).replace(",", "").replace("km", "").strip()
    try:
        return float(val)
    except ValueError:
        return None


def extract_brand(name: str) -> str:
    """Maruti Suzuki Alto 800  →  Maruti"""
    return str(name).strip().split()[0]


@st.cache_data
def load_and_prepare(csv_path: str):
    df = pd.read_csv(csv_path)
    df["price"] = df["car_price_in_rupees"].apply(parse_price)
    df["kms"] = df["kms_driven"].apply(parse_kms)
    df["brand"] = df["car_name"].apply(extract_brand)
    df["car_age"] = 2024 - pd.to_numeric(df["year_of_manufacture"], errors="coerce")
    df = df.dropna(subset=["price", "kms", "car_age"])
    df = df[df["price"] > 0]
    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    features = ["kms", "car_age", "fuel_type", "city", "brand"]
    target = "price"

    X = df[features].copy()
    y = df[target]

    encoders = {}
    for col in ["fuel_type", "city", "brand"]:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    return model, encoders, mae, rmse, r2, features


def safe_encode(le: LabelEncoder, val: str):
    if val in le.classes_:
        return int(le.transform([val])[0])
    return -1


# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
CSV_PATH = os.path.join(os.path.dirname(__file__), "used_car_dataset.csv")

st.title("🚗 Used Car Price Predictor")
st.markdown(
    "Predict the resale price of a used car using a **Random Forest** model "
    "trained on real Indian used-car listings."
)

if not os.path.exists(CSV_PATH):
    st.error(f"Dataset not found at `{CSV_PATH}`. Make sure `used_car_dataset.csv` is in the same folder.")
    st.stop()

with st.spinner("Loading dataset and training model…"):
    df = load_and_prepare(CSV_PATH)
    model, encoders, mae, rmse, r2, features = train_model(df)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Performance")
    st.metric("R² Score", f"{r2:.3f}")
    st.metric("MAE", f"₹ {mae/1e5:.2f} Lakh")
    st.metric("RMSE", f"₹ {rmse/1e5:.2f} Lakh")

    st.divider()
    st.header("📂 Dataset Info")
    st.metric("Total Listings", len(df))
    st.metric("Brands", df["brand"].nunique())
    st.metric("Cities", df["city"].nunique())
    fuel_counts = df["fuel_type"].value_counts()
    st.bar_chart(fuel_counts, height=160)
    st.caption("Fuel type distribution")

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab_predict, tab_explore, tab_insights = st.tabs(
    ["🔮 Predict Price", "🔍 Explore Data", "📈 Model Insights"]
)

# ── TAB 1: Predict ──────────────────────────
with tab_predict:
    st.subheader("Enter Car Details")
    col1, col2 = st.columns(2)

    with col1:
        brand_options = sorted(df["brand"].unique().tolist())
        brand = st.selectbox("Car Brand", brand_options)

        kms_driven = st.number_input(
            "Kilometres Driven",
            min_value=0,
            max_value=500_000,
            value=30_000,
            step=1000,
            format="%d",
        )

        fuel_options = sorted(df["fuel_type"].dropna().unique().tolist())
        fuel_type = st.selectbox("Fuel Type", fuel_options)

    with col2:
        mfg_year = st.slider(
            "Year of Manufacture",
            min_value=int(df["year_of_manufacture"].min()),
            max_value=2024,
            value=2019,
        )
        car_age = 2024 - mfg_year

        city_options = sorted(df["city"].dropna().unique().tolist())
        city = st.selectbox("City", city_options)

    st.divider()

    if st.button("💰 Predict Price", type="primary", use_container_width=True):
        input_data = {
            "kms": kms_driven,
            "car_age": car_age,
            "fuel_type": safe_encode(encoders["fuel_type"], fuel_type),
            "city": safe_encode(encoders["city"], city),
            "brand": safe_encode(encoders["brand"], brand),
        }
        X_input = pd.DataFrame([input_data])

        predicted_price = model.predict(X_input)[0]
        predicted_lakh = predicted_price / 1e5

        tree_preds = np.array([tree.predict(X_input)[0] for tree in model.estimators_])
        low = np.percentile(tree_preds, 10) / 1e5
        high = np.percentile(tree_preds, 90) / 1e5

        st.success("### Predicted Price")
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Estimated Price", f"₹ {predicted_lakh:.2f} Lakh")
        res_col2.metric("Lower Bound (10th %ile)", f"₹ {low:.2f} Lakh")
        res_col3.metric("Upper Bound (90th %ile)", f"₹ {high:.2f} Lakh")

        st.caption(
            f"🔧 Model inputs: Brand=**{brand}**, Fuel=**{fuel_type}**, City=**{city}**, "
            f"Age=**{car_age} yr**, KMs=**{kms_driven:,}**"
        )

        with st.expander("🔎 Similar listings in dataset"):
            similar = df[
                (df["brand"] == brand) & (df["fuel_type"] == fuel_type)
            ][["car_name", "year_of_manufacture", "kms_driven", "city", "car_price_in_rupees"]].head(8)
            if similar.empty:
                st.info("No exact matches found for this brand + fuel combination.")
            else:
                st.dataframe(similar, use_container_width=True, hide_index=True)

# ── TAB 2: Explore Data ──────────────────────
with tab_explore:
    st.subheader("Dataset Explorer")

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        f_brand = st.multiselect("Filter by Brand", sorted(df["brand"].unique()), default=[])
    with filter_col2:
        f_fuel = st.multiselect("Filter by Fuel", sorted(df["fuel_type"].dropna().unique()), default=[])
    with filter_col3:
        f_city = st.multiselect("Filter by City", sorted(df["city"].dropna().unique()), default=[])

    filtered = df.copy()
    if f_brand:
        filtered = filtered[filtered["brand"].isin(f_brand)]
    if f_fuel:
        filtered = filtered[filtered["fuel_type"].isin(f_fuel)]
    if f_city:
        filtered = filtered[filtered["city"].isin(f_city)]

    display_cols = ["car_name", "year_of_manufacture", "kms_driven", "fuel_type", "city", "car_price_in_rupees"]
    st.dataframe(filtered[display_cols].reset_index(drop=True), use_container_width=True, height=400)
    st.caption(f"Showing {len(filtered):,} of {len(df):,} records")

    st.divider()
    st.subheader("Price Distribution by Fuel Type")
    price_by_fuel = (
        filtered.groupby("fuel_type")["price"].median() / 1e5
    ).rename("Median Price (Lakh ₹)")
    if not price_by_fuel.empty:
        st.bar_chart(price_by_fuel)

# ── TAB 3: Model Insights ───────────────────
with tab_insights:
    st.subheader("Feature Importance")
    fi = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    st.bar_chart(fi)

    st.divider()
    st.subheader("Price Trends")
    trend_col1, trend_col2 = st.columns(2)

    with trend_col1:
        st.markdown("**Average Price by Year of Manufacture**")
        yr_price = (
            df.groupby("year_of_manufacture")["price"].mean() / 1e5
        ).rename("Avg Price (Lakh ₹)")
        st.line_chart(yr_price)

    with trend_col2:
        st.markdown("**Average Price by Brand (Top 15)**")
        brand_price = (
            df.groupby("brand")["price"].median() / 1e5
        ).nlargest(15).rename("Median Price (Lakh ₹)")
        st.bar_chart(brand_price)

    st.divider()
    st.subheader("Prediction vs Actual (Test Set)")
    X_all = df[["kms", "car_age", "fuel_type", "city", "brand"]].copy()
    for col in ["fuel_type", "city", "brand"]:
        X_all[col] = encoders[col].transform(X_all[col].astype(str))
    _, X_test_full, _, y_test_full = train_test_split(
        X_all, df["price"], test_size=0.2, random_state=42
    )
    preds_full = model.predict(X_test_full)

    scatter_df = pd.DataFrame({
        "Actual (Lakh ₹)": y_test_full.values / 1e5,
        "Predicted (Lakh ₹)": preds_full / 1e5,
    })
    st.scatter_chart(scatter_df, x="Actual (Lakh ₹)", y="Predicted (Lakh ₹)", height=400)
    st.caption("Points closer to the diagonal = more accurate predictions.")
