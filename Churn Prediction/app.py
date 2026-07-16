from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.train_ann_churn import add_cdr_features

# =========================================
# PATH CONFIGURATION
# =========================================
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "metrics.json"

INPUT_COLUMNS = [
    "Phone Number", "Account Length", "VMail Message", "Day Mins", "Day Calls",
    "Day Charge", "Eve Mins", "Eve Calls", "Eve Charge", "Night Mins",
    "Night Calls", "Night Charge", "Intl Mins", "Intl Calls", "Intl Charge", "CustServ Calls"
]

DEFAULT_CUSTOMER = {
    "Phone Number": "000-0000", "Account Length": 100, "VMail Message": 8,
    "Day Mins": 180.0, "Day Calls": 100, "Day Charge": 30.6,
    "Eve Mins": 200.0, "Eve Calls": 100, "Eve Charge": 17.0,
    "Night Mins": 200.0, "Night Calls": 100, "Night Charge": 9.0,
    "Intl Mins": 10.0, "Intl Calls": 4, "Intl Charge": 2.7, "CustServ Calls": 1,
}

# =========================================
# PAGE CONFIG
# =========================================
st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================
# THEME / STYLING
# =========================================
PRIMARY = "#3B6DF2"      # signal blue
SECONDARY = "#7C5CFC"    # violet
ACCENT = "#0EA394"       # teal
DANGER = "#E23A52"       # churn red
WARNING = "#E5920A"      # medium risk amber
SUCCESS = "#0EA394"      # retained teal
INK = "#101828"
MUTED = "#5B6B85"
LINE = "#E2E8F5"
CARD_BG = "#FFFFFF"
PAGE_BG = "#F5F7FC"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

/* ---------- Hide the native Streamlit sidebar completely ---------- */
[data-testid="stSidebar"], [data-testid="collapsedControl"] {{
    display: none !important;
}}
[data-testid="stAppViewContainer"] > .main {{
    margin-left: 0 !important;
}}

/* ---------- Hard reset to light theme ---------- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stAppViewContainer"] > .main,
.stApp, [data-testid="stHeader"] {{
    background-color: {PAGE_BG} !important;
    color: {INK} !important;
}}
[data-testid="stHeader"] {{ background: transparent !important; }}

* {{ font-family: 'Inter', sans-serif; }}

.stApp {{
    background:
        radial-gradient(1200px 600px at 10% -10%, rgba(59,109,242,0.07), transparent),
        radial-gradient(1000px 500px at 100% 0%, rgba(124,92,252,0.07), transparent),
        {PAGE_BG} !important;
}}

.block-container {{
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}}

/* ---------- Generic text contrast fix ---------- */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
label, .stCaption, [data-testid="stCaptionContainer"],
h1, h2, h3, h4, h5, h6 {{
    color: {INK} !important;
}}

/* ---------- Inputs ---------- */
input, textarea, select,
[data-baseweb="input"] input, [data-baseweb="select"] div {{
    background-color: {CARD_BG} !important;
    color: {INK} !important;
    border-color: {LINE} !important;
}}
[data-testid="stNumberInput"] button {{
    background-color: {CARD_BG} !important;
    color: {INK} !important;
}}

/* ---------- Top bar ---------- */
.topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 24px;
    border-radius: 16px;
    background: {CARD_BG};
    border: 1px solid {LINE};
    box-shadow: 0 4px 16px -10px rgba(16,24,40,0.10);
    margin-bottom: 22px;
}}
.topbar-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 18px;
    font-weight: 800;
    color: {INK} !important;
}}
.topbar-brand span.dot {{
    width: 10px; height: 10px; border-radius: 50%;
    background: {ACCENT};
    box-shadow: 0 0 10px rgba(14,163,148,0.6);
    display: inline-block;
}}
.topbar-meta {{
    display: flex;
    align-items: center;
    gap: 22px;
    font-size: 13px;
    color: {MUTED} !important;
}}
.topbar-meta .chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    background: {PAGE_BG};
    border: 1px solid {LINE};
    font-weight: 600;
    color: {INK} !important;
}}

/* ---------- Hero banner ---------- */
.hero {{
    position: relative;
    padding: 42px 40px;
    border-radius: 20px;
    background: linear-gradient(135deg, {PRIMARY} 0%, {SECONDARY} 55%, {ACCENT} 100%);
    box-shadow: 0 20px 45px -20px rgba(59,109,242,0.45);
    margin-bottom: 28px;
    overflow: hidden;
}}
.hero::before {{
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(255,255,255,0.20), transparent 70%);
    border-radius: 50%;
}}
.hero::after {{
    content: "";
    position: absolute;
    bottom: -80px; left: 20%;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(255,255,255,0.12), transparent 70%);
    border-radius: 50%;
}}
.hero-tag {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255,255,255,0.20);
    border: 1px solid rgba(255,255,255,0.35);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    margin-bottom: 18px;
    color: #FFFFFF !important;
}}
.hero-title {{
    font-size: 38px;
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 8px 0;
    letter-spacing: -0.01em;
    color: #FFFFFF !important;
}}
.hero-sub {{
    font-size: 16px;
    font-weight: 400;
    color: rgba(255,255,255,0.92) !important;
    max-width: 700px;
    margin: 0 0 20px 0;
}}
.hero-stack-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}}
.hero-stack-row .stack-chip {{
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.30);
    padding: 6px 14px;
    border-radius: 10px;
    font-size: 12.5px;
    font-weight: 600;
    color: #FFFFFF !important;
}}

/* ---------- Section headers ---------- */
.section-title {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 24px;
    font-weight: 700;
    color: {INK} !important;
    margin: 10px 0 4px 0;
}}
.section-title .pill {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px; height: 34px;
    border-radius: 10px;
    font-size: 16px;
    background: linear-gradient(135deg, {PRIMARY}, {SECONDARY});
    color: white !important;
    flex-shrink: 0;
}}
.section-caption {{
    color: {MUTED} !important;
    font-size: 14px;
    margin: 0 0 20px 44px;
}}

/* ---------- Cards ---------- */
.info-card {{
    background: {CARD_BG};
    border: 1px solid {LINE};
    padding: 22px 26px;
    border-radius: 16px;
    box-shadow: 0 4px 16px -10px rgba(16,24,40,0.08);
    margin-bottom: 22px;
}}
.info-card p {{
    color: {INK} !important;
    font-size: 14.5px;
    line-height: 1.7;
    margin: 0 0 10px 0;
}}
.info-card p:last-child {{ margin-bottom: 0; }}

/* ---------- KPI metric cards ---------- */
div[data-testid="stMetric"] {{
    background: {CARD_BG} !important;
    border: 1px solid {LINE};
    border-radius: 14px;
    padding: 16px 18px 12px 18px;
    box-shadow: 0 4px 14px -10px rgba(16,24,40,0.10);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
div[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 10px 22px -10px rgba(59,109,242,0.30);
}}
div[data-testid="stMetric"] label {{
    color: {MUTED} !important;
    font-weight: 600 !important;
    font-size: 12px !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
div[data-testid="stMetricValue"] {{
    color: {INK} !important;
    font-weight: 800 !important;
}}

/* ---------- Badges ---------- */
.badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 10px 18px;
    border-radius: 12px;
    font-weight: 700;
    font-size: 15px;
    width: fit-content;
}}
.badge-danger {{ background: rgba(226,58,82,0.10); color: {DANGER} !important; border: 1px solid rgba(226,58,82,0.35); }}
.badge-success {{ background: rgba(14,163,148,0.10); color: {ACCENT} !important; border: 1px solid rgba(14,163,148,0.35); }}

.risk-meter-wrap {{ margin-top: 10px; margin-bottom: 4px; }}
.risk-meter-track {{
    height: 12px;
    width: 100%;
    border-radius: 999px;
    background: {LINE};
    overflow: hidden;
    position: relative;
}}
.risk-meter-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {SUCCESS}, {WARNING}, {DANGER});
}}
.risk-meter-labels {{
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: {MUTED} !important;
    margin-top: 4px;
}}

/* ---------- Expander ---------- */
div[data-testid="stExpander"] {{
    border: 1px solid {LINE} !important;
    border-radius: 14px !important;
    background: {CARD_BG} !important;
}}
div[data-testid="stExpander"] summary {{ color: {INK} !important; }}

/* ---------- Buttons ---------- */
.stButton>button {{
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid {LINE};
    background: {CARD_BG};
    color: {INK} !important;
}}
.stDownloadButton>button {{
    border-radius: 10px;
    font-weight: 600;
    border: none;
    background: linear-gradient(135deg, {PRIMARY}, {SECONDARY});
    color: white !important;
}}

/* ---------- File uploader ---------- */
[data-testid="stFileUploaderDropzone"] {{
    background: {CARD_BG} !important;
    border: 1.5px dashed {LINE} !important;
}}
[data-testid="stFileUploaderDropzone"] * {{ color: {MUTED} !important; }}

/* ---------- Divider ---------- */
.soft-divider {{
    height: 1px;
    background: linear-gradient(90deg, transparent, {LINE}, transparent);
    margin: 40px 0;
    border: none;
}}

/* ---------- Footer ---------- */
.footer {{
    text-align: center;
    padding: 26px 0 10px 0;
    color: {MUTED} !important;
    font-size: 13.5px;
}}
.footer p {{ color: {MUTED} !important; }}
.footer .stack {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: {MUTED} !important;
}}
</style>
""", unsafe_allow_html=True)


# =========================================
# CHART DEFAULTS
# =========================================
def apply_chart_theme(fig, height=None):
    layout_kwargs = dict(
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font=dict(family="Inter", color=INK),
        legend=dict(font=dict(color=INK)),
        margin=dict(l=40, r=30, t=40, b=40),
    )
    if height:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, color=INK)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, color=INK)
    return fig


# =========================================
# MODEL LOADING & BACKEND LOGIC
# =========================================
@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    live_ann = joblib.load(MODEL_DIR / "live_ann_mlp.joblib")
    hist_gb = joblib.load(MODEL_DIR / "hist_gb.joblib")

    random_forest = None
    try:
        random_forest = joblib.load(MODEL_DIR / "random_forest.joblib")
    except Exception:
        random_forest = None

    metrics = {}
    if REPORT_PATH.exists():
        metrics = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    return preprocessor, live_ann, random_forest, hist_gb, metrics


def prepare_customer(customer: dict, preprocessor) -> pd.DataFrame:
    row = pd.DataFrame([customer], columns=INPUT_COLUMNS)
    row = row.drop(columns=["Phone Number"])
    prepared = add_cdr_features(row)

    expected_columns = getattr(preprocessor, "feature_names_in_", None)
    if expected_columns is not None:
        prepared = prepared.reindex(columns=list(expected_columns), fill_value=0)

    return prepared


def predict_churn(customer: dict) -> dict:
    preprocessor, live_ann, random_forest, hist_gb, metrics = load_artifacts()
    prepared = prepare_customer(customer, preprocessor)
    transformed = preprocessor.transform(prepared)

    probabilities = {
        "ANN": float(live_ann.predict_proba(transformed)[:, 1][0]),
        "Gradient Boosting": float(hist_gb.predict_proba(transformed)[:, 1][0]),
    }

    if random_forest is not None:
        probabilities["Random Forest"] = float(random_forest.predict_proba(transformed)[:, 1][0])

    weights = metrics.get("stack_meta_learner_weights", {})
    ann_w = max(float(weights.get("ann", 1.0)), 0.0)
    gb_w = max(float(weights.get("hist_gb", 1.0)), 0.0)
    rf_w = max(float(weights.get("random_forest", 1.0)), 0.0) if random_forest is not None else 0.0
    total = ann_w + gb_w + rf_w
    if total <= 0:
        total = len(probabilities)
        ann_w = gb_w = 1.0
        rf_w = 1.0 if random_forest is not None else 0.0

    risk = (
        probabilities["ANN"] * ann_w
        + probabilities["Gradient Boosting"] * gb_w
        + probabilities.get("Random Forest", 0.0) * rf_w
    ) / total

    model_note = "ANN + Random Forest + Gradient Boosting live scoring" if random_forest is not None else "ANN + Gradient Boosting live scoring"

    threshold = float(metrics.get("decision_threshold", 0.5))
    is_churn = risk >= threshold
    prediction = "Churn" if is_churn else "Not Churn"
    status = "High Churn Risk" if is_churn else "Likely Retained"

    return {
        "risk": float(risk),
        "threshold": threshold,
        "prediction": prediction,
        "status": status,
        "probabilities": probabilities,
        "model_note": model_note,
        "metrics": metrics,
    }


def predict_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    output = []
    for _, row in df.iterrows():
        customer_data = row.to_dict()
        res = predict_churn(customer_data)
        customer_data["Prediction"] = res["prediction"]
        customer_data["Status"] = res["status"]
        customer_data["Risk Score (%)"] = round(res["risk"] * 100, 2)

        threshold = res["threshold"]
        if res["risk"] >= threshold:
            customer_data["Risk_Level"] = "High Risk"
        elif res["risk"] >= (threshold * 0.6):
            customer_data["Risk_Level"] = "Medium Risk"
        else:
            customer_data["Risk_Level"] = "Low Risk"

        output.append(customer_data)
    return pd.DataFrame(output)


def number_input(label: str, value: float, min_value: float | None = None, step: float = 1.0):
    if isinstance(value, int) and isinstance(step, int):
        resolved_min = 0 if min_value is None else int(min_value)
        return st.number_input(label, min_value=resolved_min, value=int(value), step=int(step))

    resolved_min = 0.0 if min_value is None else float(min_value)
    return st.number_input(label, min_value=resolved_min, value=float(value), step=float(step))


preprocessor, live_ann, random_forest, hist_gb, metrics = load_artifacts()
stack_items = ["ANN (MLP)", "Gradient Boosting"]
if random_forest is not None:
    stack_items.append("Random Forest")

# =========================================
# TOP BAR
# =========================================
threshold_display = f"{float(metrics.get('decision_threshold', 0.5)) * 100:.1f}%" if metrics.get("decision_threshold") is not None else "—"
st.markdown(f"""
<div class="topbar">
    <div class="topbar-brand"><span class="dot"></span> Telecom Churn AI</div>
    <div class="topbar-meta">
        <span class="chip">🧠 {' + '.join(stack_items)}</span>
        <span class="chip">🎯 Threshold: {threshold_display}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================
# HERO
# =========================================
st.markdown(f"""
<div class="hero">
    <div class="hero-tag">📡 Signal Intelligence Platform</div>
    <div class="hero-title">Telecom Churn Prediction System</div>
    <p class="hero-sub">A stacked meta-learner (ANN + Gradient Boosting{" + Random Forest" if random_forest is not None else ""})
    scores live Call Detail Records to flag customers at risk of churn — before they walk.</p>
    <div class="hero-stack-row">
        <span class="stack-chip">👤 Single Prediction</span>
        <span class="stack-chip">📂 Bulk Upload</span>
        <span class="stack-chip">📊 Risk Stratification</span>
        <span class="stack-chip">📈 Diagnostics</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================
# SECTION 1: OVERVIEW
# =========================================
st.markdown("""
<div class="info-card">
<p><strong>🎯 What this does</strong><br>
This system leverages a powerful meta-learner stack to predict telecom customer churn
with high accuracy using Call Detail Records (CDR).</p>
<p><strong>🚀 Capabilities</strong><br>
👤 <strong>Single Prediction</strong> — live scoring for individual customers on the fly &nbsp;·&nbsp;
📂 <strong>Bulk Upload</strong> — seamless CSV processing for entire datasets &nbsp;·&nbsp;
📊 <strong>Risk Stratification</strong> — intelligent Low / Medium / High categorization</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title"><span class="pill">📊</span> Ensemble Model Performance</div>'
    '<p class="section-caption">Aggregate scores across the full validation set</p>',
    unsafe_allow_html=True,
)
metric_cols = st.columns(5)
metric_cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
metric_cols[1].metric("Precision", f"{metrics.get('precision', 0) * 100:.2f}%")
metric_cols[2].metric("Recall", f"{metrics.get('recall', 0) * 100:.2f}%")
metric_cols[3].metric("F1 Score", f"{metrics.get('f1', 0) * 100:.2f}%")
metric_cols[4].metric("ROC-AUC", f"{metrics.get('roc_auc', 0) * 100:.2f}%")

st.markdown(
    '<div class="section-title"><span class="pill">⚙️</span> Active Model Stack</div>'
    '<p class="section-caption">Base learners feeding the meta-learner</p>',
    unsafe_allow_html=True,
)
stack_cols = st.columns(len(stack_items))
for col, item in zip(stack_cols, stack_items):
    col.markdown(f"""
    <div class="info-card" style="text-align:center; padding:18px 12px;">
        <p style="font-weight:700; font-size:15px; margin:0;">{item}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

# =========================================
# SECTION 2: SINGLE PREDICTION
# =========================================
st.markdown(
    '<div class="section-title"><span class="pill">👤</span> Single Customer Prediction</div>'
    '<p class="section-caption">Adjust a customer\'s CDR profile and score it instantly</p>',
    unsafe_allow_html=True,
)

with st.expander("📝 Edit Customer Details", expanded=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**👤 General Info**")
        phone_number = st.text_input("Phone Number", DEFAULT_CUSTOMER["Phone Number"])
        account_length = number_input("Account Length", DEFAULT_CUSTOMER["Account Length"], step=1)
        vmail_message = number_input("VMail Message", DEFAULT_CUSTOMER["VMail Message"], step=1)
        custserv_calls = number_input("Customer Service Calls", DEFAULT_CUSTOMER["CustServ Calls"], step=1)

        st.markdown("**🌍 International**")
        intl_mins = number_input("Intl Minutes", DEFAULT_CUSTOMER["Intl Mins"], step=0.1)
        intl_calls = number_input("Intl Calls", DEFAULT_CUSTOMER["Intl Calls"], step=1)
        intl_charge = number_input("Intl Charge", DEFAULT_CUSTOMER["Intl Charge"], step=0.01)

    with col2:
        st.markdown("**☀️ Day Usage**")
        day_mins = number_input("Day Minutes", DEFAULT_CUSTOMER["Day Mins"], step=0.1)
        day_calls = number_input("Day Calls", DEFAULT_CUSTOMER["Day Calls"], step=1)
        day_charge = number_input("Day Charge", DEFAULT_CUSTOMER["Day Charge"], step=0.01)

        st.markdown("**🌇 Evening Usage**")
        eve_mins = number_input("Evening Minutes", DEFAULT_CUSTOMER["Eve Mins"], step=0.1)
        eve_calls = number_input("Evening Calls", DEFAULT_CUSTOMER["Eve Calls"], step=1)
        eve_charge = number_input("Evening Charge", DEFAULT_CUSTOMER["Eve Charge"], step=0.01)

    with col3:
        st.markdown("**🌙 Night Usage**")
        night_mins = number_input("Night Minutes", DEFAULT_CUSTOMER["Night Mins"], step=0.1)
        night_calls = number_input("Night Calls", DEFAULT_CUSTOMER["Night Calls"], step=1)
        night_charge = number_input("Night Charge", DEFAULT_CUSTOMER["Night Charge"], step=0.01)

customer = {
    "Phone Number": phone_number, "Account Length": account_length, "VMail Message": vmail_message,
    "Day Mins": day_mins, "Day Calls": day_calls, "Day Charge": day_charge,
    "Eve Mins": eve_mins, "Eve Calls": eve_calls, "Eve Charge": eve_charge,
    "Night Mins": night_mins, "Night Calls": night_calls, "Night Charge": night_charge,
    "Intl Mins": intl_mins, "Intl Calls": intl_calls, "Intl Charge": intl_charge,
    "CustServ Calls": custserv_calls,
}

result = predict_churn(customer)
risk_pct = result["risk"] * 100
threshold_pct = result["threshold"] * 100

left, right = st.columns([1, 1])
with left:
    st.markdown("#### Prediction Result")

    if result["prediction"] == "Churn":
        st.markdown(
            f'<div class="badge badge-danger">🚨 {result["status"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="badge badge-success">✅ {result["status"]}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="risk-meter-wrap">
            <div class="risk-meter-track">
                <div class="risk-meter-fill" style="width:{min(max(risk_pct,0),100):.1f}%;"></div>
            </div>
            <div class="risk-meter-labels">
                <span>0% risk</span>
                <span>Threshold: {threshold_pct:.1f}%</span>
                <span>100% risk</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mcol1, mcol2 = st.columns(2)
    mcol1.metric("Churn Risk Score", f"{risk_pct:.2f}%")
    mcol2.metric("Decision Threshold", f"{threshold_pct:.2f}%")
    st.caption(f"Model used: {result['model_note']}")

with right:
    st.markdown("#### Individual Model Signals")
    signal_df = pd.DataFrame({
        "Model": list(result["probabilities"].keys()),
        "Churn Probability": [value * 100 for value in result["probabilities"].values()],
    })
    fig_signals = go.Figure(data=[go.Bar(
        x=signal_df["Model"],
        y=signal_df["Churn Probability"],
        marker_color=[PRIMARY, SECONDARY, ACCENT][: len(signal_df)],
        text=[f"{v:.1f}%" for v in signal_df["Churn Probability"]],
        textposition="outside",
        textfont=dict(color=INK),
    )])
    fig_signals.update_layout(yaxis_title="Churn Probability (%)", yaxis_range=[0, 100])
    apply_chart_theme(fig_signals, height=300)
    st.plotly_chart(fig_signals, use_container_width=True, theme=None)

st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

# =========================================
# SECTION 3: BULK UPLOAD & INSIGHTS
# =========================================
st.markdown(
    '<div class="section-title"><span class="pill">📂</span> Bulk Data Processing</div>'
    '<p class="section-caption">Score an entire customer base and export retention-ready results</p>',
    unsafe_allow_html=True,
)

st.markdown("""
<div class="info-card">
<p>Upload your customer dataset in CSV format. The meta-learner will process all records,
allocate risk scores, and generate strategic insights for retention campaigns.</p>
</div>
""", unsafe_allow_html=True)

sample_df = pd.DataFrame([DEFAULT_CUSTOMER])
st.download_button("📥 Download Sample CSV", sample_df.to_csv(index=False), "sample_customer_dataset.csv", "text/csv")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]

    if missing:
        st.error(f"Missing required columns: {missing}")
    else:
        with st.spinner("🔄 Running Meta-Learner predictions..."):
            result_df = predict_dataframe(df)

        st.success(f"✅ Prediction completed for {len(result_df)} customers.")

        st.markdown("#### 📊 Customer Risk Distribution")
        risk_counts = result_df['Risk_Level'].value_counts().reindex(
            ['Low Risk', 'Medium Risk', 'High Risk'], fill_value=0
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            fig = go.Figure(data=[go.Pie(
                labels=risk_counts.index,
                values=risk_counts.values,
                hole=0.55,
                marker_colors=[SUCCESS, WARNING, DANGER],
                sort=False,
                textfont=dict(color="white"),
            )])
            fig.update_layout(
                title=dict(text="Churn Risk Stratification", font=dict(color=INK)),
                annotations=[dict(text=f"{len(result_df)}<br>customers", x=0.5, y=0.5,
                                  font_size=15, showarrow=False, font=dict(color=INK))],
            )
            apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True, theme=None)

        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.metric("Total Customers Processed", len(result_df))
            st.metric("🔴 High Risk Identified", risk_counts.get("High Risk", 0))
            st.metric("🟡 Medium Risk", risk_counts.get("Medium Risk", 0))
            st.metric("🟢 Low Risk", risk_counts.get("Low Risk", 0))

        st.markdown("""
        <div class="info-card">
        <p><strong>💡 Recommendations</strong></p>
        <p>🔴 <strong>High Risk</strong> — Immediate personalized outreach.<br>
        🟡 <strong>Medium Risk</strong> — Monitor closely, send targeted promos.<br>
        🟢 <strong>Low Risk</strong> — Focus on upselling premium services.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📋 Prediction Results Data")
        st.dataframe(result_df, use_container_width=True)

        st.download_button(
            "📥 Download Final Predictions",
            result_df.to_csv(index=False),
            file_name="customer_predictions.csv",
            mime="text/csv",
        )

st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

# =========================================
# SECTION 4: MODEL PERFORMANCE / DIAGNOSTICS
# =========================================
st.markdown(
    '<div class="section-title"><span class="pill">📈</span> Model Performance & Diagnostics</div>'
    '<p class="section-caption">Historical training performance and ensemble weighting</p>',
    unsafe_allow_html=True,
)

st.markdown("""
<div class="info-card">
<p>This section provides a deep dive into the historical training performance and
the active weights of the meta-learner ensemble.</p>
</div>
""", unsafe_allow_html=True)

if not metrics:
    st.warning("⚠️ No metrics.json found in the reports directory. Please train the model first.")
else:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Performance Radar**")
        radar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
        radar_values = [
            metrics.get('accuracy', 0),
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1', 0),
            metrics.get('roc_auc', 0)
        ]

        radar_metrics.append(radar_metrics[0])
        radar_values.append(radar_values[0])

        fig_radar = go.Figure(data=go.Scatterpolar(
            r=[v * 100 for v in radar_values],
            theta=radar_metrics,
            fill='toself',
            marker_color=PRIMARY,
            line_color=SECONDARY,
            fillcolor="rgba(124,92,252,0.25)",
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor=LINE, color=INK),
                angularaxis=dict(color=INK),
                bgcolor=CARD_BG,
            ),
            showlegend=False,
        )
        apply_chart_theme(fig_radar)
        st.plotly_chart(fig_radar, use_container_width=True, theme=None)

    with col2:
        st.markdown("**Meta-Learner Weights**")
        weights = metrics.get("stack_meta_learner_weights", {})
        if weights:
            model_names = list(weights.keys())
            model_weights = [float(w) for w in weights.values()]

            fig_weights = go.Figure(data=[go.Bar(
                x=model_names,
                y=model_weights,
                marker_color=[SECONDARY, PRIMARY, ACCENT][: len(model_names)],
                text=[f"{w:.2f}" for w in model_weights],
                textposition="outside",
                textfont=dict(color=INK),
            )])
            fig_weights.update_layout(xaxis_title="Base Models", yaxis_title="Ensemble Weight")
            apply_chart_theme(fig_weights)
            st.plotly_chart(fig_weights, use_container_width=True, theme=None)
        else:
            st.info("No ensemble weights found in metrics. Using equal weighting.")

    if "confusion_matrix" in metrics:
        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
        st.markdown("**🔍 Confusion Matrix**")

        cm = np.array(metrics["confusion_matrix"])
        x_labels = ['Predicted: Retained', 'Predicted: Churn']
        y_labels = ['Actual: Churn', 'Actual: Retained']  # matches original row order (top->bottom)
        z = cm  # rows kept exactly as original data/order

        zmax = float(cm.max()) if cm.max() > 0 else 1.0

        fig_cm = go.Figure(data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale=[[0, "#EAF0FE"], [0.5, PRIMARY], [1, SECONDARY]],
            showscale=True,
            zmin=0,
            zmax=zmax,
        ))

        annotations = []
        for i, row in enumerate(z):
            for j, val in enumerate(row):
                intensity = val / zmax if zmax else 0
                text_color = "white" if intensity > 0.5 else INK
                annotations.append(dict(
                    x=x_labels[j], y=y_labels[i],
                    text=str(int(val)),
                    showarrow=False,
                    font=dict(color=text_color, size=18, family="Inter"),
                ))
        fig_cm.update_layout(annotations=annotations, height=380)
        apply_chart_theme(fig_cm, height=380)
        fig_cm.update_xaxes(side="top")
        st.plotly_chart(fig_cm, use_container_width=True, theme=None)

# =========================================
# FOOTER
# =========================================
st.markdown(f"""
<div class="footer">
    <hr class="soft-divider">
    <p>📡 Telecom Churn Prediction System</p>
    <p class="stack">Scikit-Learn · ANN · Gradient Boosting{" · Random Forest" if random_forest is not None else ""} · Streamlit · Plotly</p>
</div>
""", unsafe_allow_html=True)