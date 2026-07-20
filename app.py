"""
Household Global Active Power Predictor
=========================================
A Streamlit web app that uses a trained Multiple Linear Regression model
to predict household Global Active Power (kW) from electrical readings.

Author  : (your name)
Model   : electricity_model.pkl  (sklearn LinearRegression, 9 input features)
Scaler  : scaler.pkl             (sklearn StandardScaler, fit on the same 9 features)

Run with:
    streamlit run app.py
"""

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------------------------------------
# PAGE CONFIG  (must be the first Streamlit command executed)
# --------------------------------------------------------------------------------
st.set_page_config(
    page_title="Household Power Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------
# CONSTANTS
# --------------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "electricity_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

# Order matters: this MUST match the column order the scaler/model were fit on.
FEATURE_ORDER = [
    "Voltage",
    "Global_reactive_power",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Hour",
    "Month",
    "weekend",
]

# ------------------------------------------------------------------------------
# EDIT ME: Paste your notebook's evaluation metrics here.
# These are NOT recomputed by the app -- they are the numbers you got when you
# evaluated the trained model on your test set in the notebook. Replace the
# placeholder values below with your real results before deploying.
# ------------------------------------------------------------------------------
MODEL_METRICS = {
    "MAE": 0.45,
    "MSE": 0.38,
    "RMSE": 0.62,
    "R2": 0.87,
}

# Reasonable real-world bounds used for input validation / sliders.
# Adjust these to match the min/max ranges seen in your training dataset.
FEATURE_BOUNDS = {
    "Voltage": (220.0, 255.0, 240.0),                # (min, max, default)
    "Global_reactive_power": (0.0, 1.5, 0.12),
    "Global_intensity": (0.2, 50.0, 4.6),
    "Sub_metering_1": (0.0, 90.0, 1.1),
    "Sub_metering_2": (0.0, 90.0, 1.3),
    "Sub_metering_3": (0.0, 40.0, 6.5),
    "Hour": (0, 23, 12),
    "Month": (1, 12, 6),
}

# --------------------------------------------------------------------------------
# CUSTOM CSS -- modern, clean styling
# --------------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* ---------- Color palette ----------
           Background : near-black navy
           Cards      : slightly lighter navy
           Accent     : neon blue
           Text       : light gray / white
        ------------------------------------- */

        /* Overall page */
        .stApp {
            background-color: #0a0e17;
            color: #e6ecf5;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #060a12;
            border-right: 1px solid #14304d;
        }
        section[data-testid="stSidebar"] * {
            color: #e6ecf5 !important;
        }
        section[data-testid="stSidebar"] .stRadio > label {
            font-weight: 600;
        }
        section[data-testid="stSidebar"] h2 {
            color: #00d4ff !important;
            text-shadow: 0 0 12px rgba(0, 212, 255, 0.5);
        }

        /* Headings */
        h1, h2, h3 {
            color: #00d4ff !important;
            font-family: 'Segoe UI', sans-serif;
            text-shadow: 0 0 10px rgba(0, 212, 255, 0.25);
        }
        h4, h5, h6, p, li, span, label, .stMarkdown {
            color: #cfd8e8;
        }

        /* Body / paragraph text inside default streamlit blocks */
        .stApp, .stApp p, .stApp li, .stApp span {
            color: #cfd8e8;
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background-color: #10192b;
            border: 1px solid #1b4d66;
            border-radius: 12px;
            padding: 18px 10px;
            box-shadow: 0 0 14px rgba(0, 212, 255, 0.12);
        }
        div[data-testid="stMetric"] label {
            color: #8fa3bf !important;
        }
        div[data-testid="stMetricValue"] {
            color: #00d4ff !important;
            text-shadow: 0 0 10px rgba(0, 212, 255, 0.4);
        }

        /* Prediction result box */
        .prediction-box {
            background: linear-gradient(135deg, #003a4d 0%, #001522 100%);
            border: 1px solid #00d4ff;
            color: #eafcff;
            padding: 28px 32px;
            border-radius: 16px;
            text-align: center;
            box-shadow: 0 0 30px rgba(0, 212, 255, 0.35);
            margin-top: 18px;
        }
        .prediction-box h2 {
            color: #00d4ff !important;
            text-shadow: 0 0 14px rgba(0, 212, 255, 0.6);
            margin-bottom: 4px;
        }
        .prediction-box p {
            color: #aee9ff;
            font-size: 15px;
            margin-top: 6px;
        }

        /* Error box */
        .error-box {
            background: #2a0f14;
            border-left: 5px solid #ff4d6d;
            padding: 16px 20px;
            border-radius: 8px;
            color: #ffb3c0;
        }

        /* Card container */
        .info-card {
            background-color: #10192b;
            border: 1px solid #1b4d66;
            border-radius: 14px;
            padding: 22px 26px;
            box-shadow: 0 0 14px rgba(0, 212, 255, 0.08);
            margin-bottom: 16px;
            color: #cfd8e8;
        }
        .info-card b {
            color: #00d4ff;
        }

        /* Inputs, sliders, number inputs, radio */
        .stNumberInput input, .stTextInput input {
            background-color: #10192b !important;
            color: #e6ecf5 !important;
            border: 1px solid #1b4d66 !important;
        }
        .stSlider [data-baseweb="slider"] {
            color: #00d4ff;
        }

        /* Buttons */
        .stButton button, button[kind="formSubmit"] {
            background: linear-gradient(135deg, #00d4ff 0%, #0080a3 100%) !important;
            color: #001522 !important;
            font-weight: 700 !important;
            border: none !important;
            box-shadow: 0 0 16px rgba(0, 212, 255, 0.4);
        }
        .stButton button:hover, button[kind="formSubmit"]:hover {
            box-shadow: 0 0 24px rgba(0, 212, 255, 0.7);
        }

        /* DataFrames / tables */
        div[data-testid="stDataFrame"] {
            background-color: #10192b;
            border-radius: 8px;
        }

        /* Info / warning boxes from st.info etc. */
        div[data-testid="stAlert"] {
            background-color: #10192b;
            border: 1px solid #1b4d66;
            color: #cfd8e8;
        }

        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )



# --------------------------------------------------------------------------------
# CACHED RESOURCE LOADING
# --------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained model and scaler...")
def load_artifacts():
    """
    Load the trained regression model and the fitted scaler from disk.
    Cached so the (potentially large) pickle files are only read once per session.
    """
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError(
            "Could not find 'electricity_model.pkl' and/or 'scaler.pkl'. "
            "Make sure both files sit in the same folder as app.py."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# --------------------------------------------------------------------------------
# PREDICTION HELPER
# --------------------------------------------------------------------------------
def predict_power(model, scaler, raw_input: dict) -> float:
    """
    Scale the raw feature dict (in FEATURE_ORDER) using the fitted scaler,
    then run the model to predict Global Active Power in kW.
    """
    ordered_values = [raw_input[feat] for feat in FEATURE_ORDER]
    input_array = np.array(ordered_values, dtype=float).reshape(1, -1)

    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input)

    return float(prediction[0])


# --------------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## ⚡ Power Predictor")
        st.markdown("---")
        page = st.radio(
            "Navigate",
            options=["Home", "Prediction", "Model Performance", "Dataset Information", "About"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("Built with Streamlit · Multiple Linear Regression")
    return page


# --------------------------------------------------------------------------------
# PAGE: HOME
# --------------------------------------------------------------------------------
def page_home():
    st.title("⚡ Household Global Active Power Predictor")
    st.markdown(
        """
        <div class="info-card">
        Welcome! This application predicts a household's <b>Global Active Power</b>
        (in kilowatts) using a trained <b>Multiple Linear Regression</b> model.
        The model was trained on household electricity consumption data and takes
        voltage, current, sub-metering, and time-based readings as input.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="info-card">
            <h3>🔮 Predict</h3>
            Enter live electrical readings on the <b>Prediction</b> page to get
            an instant Global Active Power estimate.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-card">
            <h3>📊 Evaluate</h3>
            Check the <b>Model Performance</b> page for MAE, MSE, RMSE, and R²
            scores from testing.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="info-card">
            <h3>📁 Explore</h3>
            Visit <b>Dataset Information</b> to understand the features that
            drive the prediction.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### How it works")
    st.markdown(
        """
        1. You provide 9 electrical readings (voltage, reactive power, current, sub-meterings, hour, month, weekend flag).
        2. The readings are scaled using the same `StandardScaler` fitted during training.
        3. The scaled readings are passed to the trained `LinearRegression` model.
        4. The model returns a predicted **Global Active Power** value in kW.
        """
    )


# --------------------------------------------------------------------------------
# PAGE: PREDICTION
# --------------------------------------------------------------------------------
def page_prediction(model, scaler):
    st.title("🔮 Predict Global Active Power")
    st.markdown("Enter the electrical readings below and click **Predict** to estimate power consumption.")

    with st.form("prediction_form"):
        st.subheader("Electrical Readings")
        c1, c2, c3 = st.columns(3)

        with c1:
            voltage = st.number_input(
                "Voltage (V)",
                min_value=FEATURE_BOUNDS["Voltage"][0],
                max_value=FEATURE_BOUNDS["Voltage"][1],
                value=FEATURE_BOUNDS["Voltage"][2],
                step=0.1,
                help="Household mains voltage in volts. Typical range ~220-255 V.",
            )
            global_reactive_power = st.number_input(
                "Global Reactive Power (kW)",
                min_value=FEATURE_BOUNDS["Global_reactive_power"][0],
                max_value=FEATURE_BOUNDS["Global_reactive_power"][1],
                value=FEATURE_BOUNDS["Global_reactive_power"][2],
                step=0.01,
                help="Household global minute-averaged reactive power.",
            )
            global_intensity = st.number_input(
                "Global Intensity (A)",
                min_value=FEATURE_BOUNDS["Global_intensity"][0],
                max_value=FEATURE_BOUNDS["Global_intensity"][1],
                value=FEATURE_BOUNDS["Global_intensity"][2],
                step=0.1,
                help="Household global minute-averaged current intensity in amperes.",
            )

        with c2:
            sub_metering_1 = st.number_input(
                "Sub Metering 1 (Wh)",
                min_value=FEATURE_BOUNDS["Sub_metering_1"][0],
                max_value=FEATURE_BOUNDS["Sub_metering_1"][1],
                value=FEATURE_BOUNDS["Sub_metering_1"][2],
                step=0.1,
                help="Energy sub-metering No. 1 -- kitchen (dishwasher, oven, microwave).",
            )
            sub_metering_2 = st.number_input(
                "Sub Metering 2 (Wh)",
                min_value=FEATURE_BOUNDS["Sub_metering_2"][0],
                max_value=FEATURE_BOUNDS["Sub_metering_2"][1],
                value=FEATURE_BOUNDS["Sub_metering_2"][2],
                step=0.1,
                help="Energy sub-metering No. 2 -- laundry room (washing machine, dryer, fridge).",
            )
            sub_metering_3 = st.number_input(
                "Sub Metering 3 (Wh)",
                min_value=FEATURE_BOUNDS["Sub_metering_3"][0],
                max_value=FEATURE_BOUNDS["Sub_metering_3"][1],
                value=FEATURE_BOUNDS["Sub_metering_3"][2],
                step=0.1,
                help="Energy sub-metering No. 3 -- water heater and air conditioner.",
            )

        with c3:
            hour = st.slider(
                "Hour of Day",
                min_value=FEATURE_BOUNDS["Hour"][0],
                max_value=FEATURE_BOUNDS["Hour"][1],
                value=FEATURE_BOUNDS["Hour"][2],
                help="Hour the reading was taken (0-23).",
            )
            month = st.slider(
                "Month",
                min_value=FEATURE_BOUNDS["Month"][0],
                max_value=FEATURE_BOUNDS["Month"][1],
                value=FEATURE_BOUNDS["Month"][2],
                help="Month the reading was taken (1-12).",
            )
            weekend_choice = st.radio(
                "Weekend?",
                options=["No (Weekday)", "Yes (Weekend)"],
                horizontal=True,
            )
            weekend = 1 if weekend_choice.startswith("Yes") else 0

        submitted = st.form_submit_button("⚡ Predict", use_container_width=True)

    if submitted:
        raw_input = {
            "Voltage": voltage,
            "Global_reactive_power": global_reactive_power,
            "Global_intensity": global_intensity,
            "Sub_metering_1": sub_metering_1,
            "Sub_metering_2": sub_metering_2,
            "Sub_metering_3": sub_metering_3,
            "Hour": hour,
            "Month": month,
            "weekend": weekend,
        }

        try:
            prediction = predict_power(model, scaler, raw_input)

            st.markdown(
                f"""
                <div class="prediction-box">
                    <h2>Predicted Global Active Power</h2>
                    <div style="font-size: 42px; font-weight: 700;">{prediction:.3f} kW</div>
                    <p>Based on the readings you entered above</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("View input summary"):
                st.dataframe(
                    pd.DataFrame([raw_input]).T.rename(columns={0: "Value"}),
                    use_container_width=True,
                )

        except Exception as e:
            st.markdown(
                f"""
                <div class="error-box">
                    <b>⚠️ Prediction failed.</b><br>
                    {str(e)}
                </div>
                """,
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------------
# PAGE: MODEL PERFORMANCE
# --------------------------------------------------------------------------------
def page_model_performance():
    st.title("📊 Model Performance")
    st.markdown(
        "Evaluation metrics computed on the held-out test set during model training "
        "(as recorded in the training notebook)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{MODEL_METRICS['MAE']:.3f}")
    m2.metric("MSE", f"{MODEL_METRICS['MSE']:.3f}")
    m3.metric("RMSE", f"{MODEL_METRICS['RMSE']:.3f}")
    m4.metric("R² Score", f"{MODEL_METRICS['R2']:.3f}")

    st.info(
        "ℹ️ These values are static and pulled directly from the training notebook's "
        "evaluation step -- update the `MODEL_METRICS` dictionary at the top of `app.py` "
        "with your own results."
    )

    st.markdown("### Metric Comparison")
    metric_df = pd.DataFrame(
        {"Metric": ["MAE", "MSE", "RMSE", "R²"], "Value": [MODEL_METRICS["MAE"], MODEL_METRICS["MSE"], MODEL_METRICS["RMSE"], MODEL_METRICS["R2"]]}
    )
    fig = px.bar(
        metric_df,
        x="Metric",
        y="Value",
        color="Metric",
        text="Value",
        color_discrete_sequence=["#00d4ff", "#0ea5e9", "#38bdf8", "#7dd3fc"],
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="#0a0e17",
        paper_bgcolor="#0a0e17",
        font_color="#cfd8e8",
        xaxis=dict(gridcolor="#1b4d66"),
        yaxis=dict(gridcolor="#1b4d66"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Model Details")
    st.markdown(
        """
        <div class="info-card">
        <ul>
            <li><b>Algorithm:</b> Multiple Linear Regression (scikit-learn)</li>
            <li><b>Input features:</b> 9 (Voltage, Global Reactive Power, Global Intensity,
                Sub Metering 1-3, Hour, Month, Weekend)</li>
            <li><b>Preprocessing:</b> StandardScaler feature scaling</li>
            <li><b>Target variable:</b> Global Active Power (kW)</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------------
# PAGE: DATASET INFORMATION
# --------------------------------------------------------------------------------
def page_dataset_info():
    st.title("📁 Dataset Information")
    st.markdown(
        """
        <div class="info-card">
        The model was trained on <b>household electric power consumption</b> data,
        recording minute-averaged electrical readings collected from a single home.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Feature Description")
    feature_desc = pd.DataFrame(
        {
            "Feature": [
                "Voltage",
                "Global_reactive_power",
                "Global_intensity",
                "Sub_metering_1",
                "Sub_metering_2",
                "Sub_metering_3",
                "Hour",
                "Month",
                "weekend",
            ],
            "Description": [
                "Minute-averaged household voltage (volts)",
                "Minute-averaged reactive power (kW)",
                "Minute-averaged current intensity (amperes)",
                "Energy used by kitchen appliances (Wh)",
                "Energy used by laundry room appliances (Wh)",
                "Energy used by water heater & AC (Wh)",
                "Hour of day the reading was taken (0-23)",
                "Month the reading was taken (1-12)",
                "1 if reading falls on a weekend, else 0",
            ],
            "Unit": ["V", "kW", "A", "Wh", "Wh", "Wh", "hour", "month", "binary"],
        }
    )
    st.dataframe(feature_desc, use_container_width=True, hide_index=True)

    st.markdown("### Target Variable")
    st.markdown(
        """
        <div class="info-card">
        <b>Global_active_power</b> -- the household global minute-averaged active
        power, measured in kilowatts (kW). This is the value the model predicts.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------------
# PAGE: ABOUT
# --------------------------------------------------------------------------------
def page_about():
    st.title("ℹ️ About This Project")
    st.markdown(
        """
        <div class="info-card">
        <h3>Project Overview</h3>
        This application demonstrates an end-to-end Machine Learning workflow:
        data preprocessing, model training, evaluation, and deployment as an
        interactive web app.
        </div>

        <div class="info-card">
        <h3>Tech Stack</h3>
        <ul>
            <li><b>Model:</b> scikit-learn Multiple Linear Regression</li>
            <li><b>Preprocessing:</b> scikit-learn StandardScaler</li>
            <li><b>Web Framework:</b> Streamlit</li>
            <li><b>Visualization:</b> Plotly</li>
        </ul>
        </div>

        <div class="info-card">
        <h3>Author</h3>
        Built as part of a Machine Learning academic project on predicting
        household electricity consumption.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------------
# MAIN APP
# --------------------------------------------------------------------------------
def main():
    inject_custom_css()
    page = render_sidebar()

    # Load model/scaler once; show a friendly error if the files are missing/corrupt.
    try:
        model, scaler = load_artifacts()
        artifacts_ok = True
    except Exception as e:
        model, scaler = None, None
        artifacts_ok = False
        st.markdown(
            f"""
            <div class="error-box">
                <b>⚠️ Could not load model artifacts.</b><br>{str(e)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Home":
        page_home()
    elif page == "Prediction":
        if artifacts_ok:
            page_prediction(model, scaler)
        else:
            st.warning("Prediction is unavailable until the model files are loaded correctly.")
    elif page == "Model Performance":
        page_model_performance()
    elif page == "Dataset Information":
        page_dataset_info()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()
