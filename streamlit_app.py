import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Serious Injury Outcome Analytics (2000-2024)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# SIDEBAR NAVIGATION & DEVICE LAYOUT PREVIEW
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 Injury Outcome Analytics")
    st.caption("Web & Mobile Responsive Dashboard")

    view_mode = st.radio(
        "Device Layout Preview",
        ["Web Desktop View", "Mobile Compact View"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### Navigation")

    modules = [
        "All Modules",
        "Descriptive Analytics",
        "Predictive Analytics",
        "Comparison Table",
        "Confusion Matrices",
        "ROC Curve",
        "Future Predictions",
    ]

    if "selected_module" not in st.session_state:
        st.session_state.selected_module = "All Modules"

    for mod in modules:
        btn_type = "primary" if st.session_state.selected_module == mod else "secondary"
        if st.button(mod, key=f"nav_{mod}", use_container_width=True, type=btn_type):
            st.session_state.selected_module = mod
            st.rerun()

is_mobile = view_mode == "Mobile Compact View"

# ---------------------------------------------------------
# CUSTOM THEME STYLING (DEEP TEAL, EMERALD & AMBER PALETTE)
# ---------------------------------------------------------
max_width_css = "460px" if is_mobile else "100%"
st.markdown(
    f"""
    <style>
    .main .block-container {{
        max-width: {max_width_css};
        margin: 0 auto;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }}
    .hero-banner {{
        background: linear-gradient(135deg, #0F766E 0%, #115E59 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        border-left: 6px solid #F59E0B;
        box-shadow: 0 4px 14px rgba(15, 118, 110, 0.18);
        margin-bottom: 1.5rem;
    }}
    .hero-banner h1 {{
        font-size: {"1.3rem" if is_mobile else "1.75rem"};
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
        font-weight: 700;
    }}
    .hero-banner p {{
        margin: 0;
        color: #CCFBF1;
        font-size: 0.95rem;
    }}
    .kpi-card {{
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        border-top: 4px solid #0F766E;
        box-shadow: 0 2px 8px rgba(19, 78, 74, 0.08);
        margin-bottom: 1rem;
    }}
    .kpi-card.amber {{
        border-top-color: #D97706;
    }}
    .kpi-card.coral {{
        border-top-color: #E11D48;
    }}
    .kpi-title {{
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #0F766E;
        margin-bottom: 0.3rem;
    }}
    .kpi-value {{
        font-size: {"1.45rem" if is_mobile else "1.85rem"};
        font-weight: 800;
        color: #134E4A;
        line-height: 1.2;
    }}
    .kpi-sub {{
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.25rem;
    }}
    .section-header {{
        background-color: #FFFFFF;
        border-left: 5px solid #0F766E;
        padding: 0.75rem 1.15rem;
        border-radius: 8px;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
        margin: 1.5rem 0 1rem 0;
        font-size: 1.15rem;
        font-weight: 700;
        color: #134E4A;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# DATA LOADING & PREPROCESSING
# ---------------------------------------------------------
@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    local_path = os.path.join(base_dir, "serious_injury.csv")
    df = None

    if os.path.exists(local_path):
        df = pd.read_csv(local_path)

    if df is None or "Severity" not in df.columns or df["Severity"].dropna().nunique() < 2:
        url = "https://raw.githubusercontent.com/bleasievallente09-glitch/serious-injury-outcome-indicators-2000-2024-updated/main/serious-injury-outcome-indicators-2000-2024-updated.csv"
        df = pd.read_csv(url)

    df["Data_value"] = pd.to_numeric(df["Data_value"], errors="coerce")
    df["Year"] = df["Period"].apply(
        lambda x: int(str(x).split("-")[0]) if "-" in str(x) else int(x)
    )
    return df

@st.cache_resource
def train_models(df):
    df_ml = df.dropna(subset=["Severity", "Data_value"]).copy()
    df_ml["Target"] = df_ml["Severity"].apply(
        lambda x: 1 if str(x).strip().lower() == "fatal" else 0
    )

    if df_ml["Target"].nunique() < 2:
        median_val = df_ml["Data_value"].median()
        df_ml["Target"] = (df_ml["Data_value"] >= median_val).astype(int)

    cat_features = ["Type", "Indicator", "Cause", "Population", "Age"]
    num_features = ["Data_value"]

    encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))
        encoders[col] = le

    X = df_ml[cat_features + num_features]
    y = df_ml["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            random_state=42, max_iter=2000, solver="liblinear", C=10.0
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
        "Random Forest": RandomForestClassifier(
            random_state=42, n_estimators=100, max_depth=5
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42, n_estimators=100, max_depth=3
        ),
    }

    metrics_list = []
    conf_matrices = {}
    roc_data = {}
    reports = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        metrics_list.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "AUC-ROC": auc,
            }
        )
        conf_matrices[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, auc)
        reports[name] = pd.DataFrame(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["Non-Fatal (0)", "Fatal (1)"],
                output_dict=True,
                zero_division=0,
            )
        ).T

    metrics_df = pd.DataFrame(metrics_list)
    return models, encoders, scaler, metrics_df, conf_matrices, roc_data, reports

df = load_data()
models, encoders, scaler, metrics_df, conf_matrices, roc_data, reports = train_models(df)

# ---------------------------------------------------------
# HERO BANNER & KPI SUMMARY CARDS (SAFE FOR MOBILE & WEB)
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>Serious Injury Outcome Indicators Analytics (2000–2024)</h1>
        <p>Descriptive Exploration, Machine Learning Classification, Model Evaluation & Future Forecasting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

total_records = len(df)
fatal_count = int((df["Severity"] == "Fatal").sum())
non_fatal_count = int((df["Severity"] != "Fatal").sum())
non_all_df = df[df["Cause"] != "All"]
top_cause = (
    non_all_df.groupby("Cause")["Data_value"].sum().idxmax()
    if len(non_all_df) > 0
    else df.groupby("Cause")["Data_value"].sum().idxmax()
)
best_row = metrics_df.sort_values(by="Accuracy", ascending=False).iloc[0]

kpi_html_cards = [
    f"""
    <div class="kpi-card">
        <div class="kpi-title">Total Dataset Records</div>
        <div class="kpi-value">{total_records:,}</div>
        <div class="kpi-sub">Indicators tracked (2000–2024)</div>
    </div>
    """,
    f"""
    <div class="kpi-card coral">
        <div class="kpi-title">Fatal vs Non-Fatal</div>
        <div class="kpi-value">{fatal_count:,} / {non_fatal_count:,}</div>
        <div class="kpi-sub">Fatal share: {(fatal_count / max(total_records, 1)) * 100:.1f}%</div>
    </div>
    """,
    f"""
    <div class="kpi-card amber">
        <div class="kpi-title">Leading Injury Cause</div>
        <div class="kpi-value" style="font-size:1.35rem;">{top_cause}</div>
        <div class="kpi-sub">Highest cumulative indicator value</div>
    </div>
    """,
    f"""
    <div class="kpi-card">
        <div class="kpi-title">Best Severity Classifier</div>
        <div class="kpi-value">{best_row["Accuracy"] * 100:.2f}%</div>
        <div class="kpi-sub">{best_row["Model"]} (AUC: {best_row["AUC-ROC"] * 100:.1f}%)</div>
    </div>
    """,
]

if is_mobile:
    for card_html in kpi_html_cards:
        st.markdown(card_html, unsafe_allow_html=True)
else:
    kpi_cols = st.columns(4)
    for idx, card_html in enumerate(kpi_html_cards):
        with kpi_cols[idx]:
            st.markdown(card_html, unsafe_allow_html=True)

selected = st.session_state.selected_module
palette_teal_amber = [
    "#0F766E", "#D97706", "#0284C7", "#E11D48", "#059669",
    "#7C3AED", "#EA580C", "#0D9488", "#CA8A04", "#2563EB",
]

# ---------------------------------------------------------
# 1. DESCRIPTIVE ANALYTICS
# ---------------------------------------------------------
if selected in ["All Modules", "Descriptive Analytics"]:
    st.markdown(
        '<div class="section-header">1. Descriptive Analytics — Serious Injury Distribution (2000–2024)</div>',
        unsafe_allow_html=True,
    )

    cause_counts = (
        df.groupby("Cause")["Data_value"]
        .sum()
        .reset_index()
        .sort_values(by="Data_value", ascending=False)
    )
    severity_counts = df.groupby("Severity")["Data_value"].sum().reset_index()

    fig_bar = px.bar(
        cause_counts,
        x="Cause",
        y="Data_value",
        color="Cause",
        title="Total Serious Injury Indicator Values by Cause (2000–2024)",
        color_discrete_sequence=palette_teal_amber,
    )
    fig_bar.update_layout(
        showlegend=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis_title="Cause",
        yaxis_title="Sum of Data Values",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    fig_pie = px.pie(
        severity_counts,
        names="Severity",
        values="Data_value",
        title="Share of Injury Values by Severity Level",
        color_discrete_sequence=["#E11D48", "#0F766E", "#F59E0B"],
        hole=0.35,
    )
    fig_pie.update_layout(paper_bgcolor="#FFFFFF")

    df_scatter = df.dropna(subset=["Data_value"]).copy()
    fig_scatter = px.scatter(
        df_scatter,
        x="Year",
        y="Data_value",
        color="Severity",
        symbol="Type",
        title="Scatter Plot: Injury Data Values Over Time (2000–2024)",
        color_discrete_map={
            "Fatal": "#E11D48",
            "Serious non-fatal": "#0F766E",
            "Serious": "#D97706",
        },
        opacity=0.75,
    )
    fig_scatter.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")

    if is_mobile:
        st.plotly_chart(fig_pie, use_container_width=True)
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        desc_cols = st.columns(2)
        with desc_cols[0]:
            st.plotly_chart(fig_pie, use_container_width=True)
        with desc_cols[1]:
            st.plotly_chart(fig_scatter, use_container_width=True)

# ---------------------------------------------------------
# 2. PREDICTIVE ANALYTICS
# ---------------------------------------------------------
def render_predictive_card(idx, name, rep_df):
    st.markdown(f"**{name} Classification Report**")
    st.dataframe(rep_df.round(2), use_container_width=True)

    row_m = metrics_df[metrics_df["Model"] == name].iloc[0]
    m_chart_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
            "Score": [
                row_m["Accuracy"],
                row_m["Precision"],
                row_m["Recall"],
                row_m["F1-Score"],
            ],
        }
    )
    fig_m = px.bar(
        m_chart_df,
        x="Metric",
        y="Score",
        text=m_chart_df["Score"].apply(lambda v: f"{v:.2%}"),
        title=f"{name} — Accuracy, Precision, Recall & F1-Score",
        color_discrete_sequence=["#0F766E" if idx % 2 == 0 else "#D97706"],
    )
    fig_m.update_traces(textposition="outside")
    fig_m.update_layout(
        yaxis_range=[0, 1.15],
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig_m, use_container_width=True)

if selected in ["All Modules", "Predictive Analytics"]:
    st.markdown(
        '<div class="section-header">2. Predictive Analytics — Classification Models (Fatal vs Non-Fatal)</div>',
        unsafe_allow_html=True,
    )

    if is_mobile:
        for idx, (name, rep_df) in enumerate(reports.items()):
            render_predictive_card(idx, name, rep_df)
    else:
        p_cols = st.columns(2)
        for idx, (name, rep_df) in enumerate(reports.items()):
            with p_cols[idx % 2]:
                render_predictive_card(idx, name, rep_df)

# ---------------------------------------------------------
# 3. COMPARISON TABLE
# ---------------------------------------------------------
if selected in ["All Modules", "Comparison Table"]:
    st.markdown(
        '<div class="section-header">3. Comparison Table — Model Performance Comparison</div>',
        unsafe_allow_html=True,
    )

    display_df = metrics_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]:
        display_df[col] = (display_df[col] * 100).round(0).astype(int).astype(str) + "%"

    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Model Performance Comparison — Accuracy, Precision, Recall & F1-Score",
        color_discrete_sequence=["#0F766E", "#D97706", "#0284C7", "#E11D48"],
    )
    fig_comp.update_layout(
        yaxis_range=[0, 1.15],
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )

    if is_mobile:
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.plotly_chart(fig_comp, use_container_width=True)
    else:
        c_cols = st.columns(2)
        with c_cols[0]:
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        with c_cols[1]:
            st.plotly_chart(fig_comp, use_container_width=True)

# ---------------------------------------------------------
# 4. CONFUSION MATRICES
# ---------------------------------------------------------
def render_cm_card(idx, name, cm):
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Non-Fatal", "Fatal"],
        y=["Non-Fatal", "Fatal"],
        color_continuous_scale="Teal" if idx % 2 == 0 else "YlOrBr",
        title=f"Confusion Matrix — {name}",
        labels=dict(x="Predicted Label", y="True Label", color="Count"),
    )
    fig_cm.update_layout(paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig_cm, use_container_width=True)

if selected in ["All Modules", "Confusion Matrices"]:
    st.markdown(
        '<div class="section-header">4. Confusion Matrices — All Classification Models</div>',
        unsafe_allow_html=True,
    )

    if is_mobile:
        for idx, (name, cm) in enumerate(conf_matrices.items()):
            render_cm_card(idx, name, cm)
    else:
        cm_cols = st.columns(2)
        for idx, (name, cm) in enumerate(conf_matrices.items()):
            with cm_cols[idx % 2]:
                render_cm_card(idx, name, cm)

# ---------------------------------------------------------
# 5. ROC CURVE & AUC COMPARISON
# ---------------------------------------------------------
if selected in ["All Modules", "ROC Curve"]:
    st.markdown(
        '<div class="section-header">5. ROC Curve & AUC Comparison</div>',
        unsafe_allow_html=True,
    )

    fig_roc = go.Figure()
    roc_colors = ["#0F766E", "#D97706", "#0284C7", "#E11D48"]
    for idx, (name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} (AUC = {auc_val:.3f})",
                line=dict(color=roc_colors[idx % len(roc_colors)], width=3),
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(color="#64748B", width=2, dash="dash"),
        )
    )
    fig_roc.update_layout(
        title="ROC Curve Comparison — Serious Injury Outcome Dataset (4 Models)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(x=0.55, y=0.1),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

# ---------------------------------------------------------
# 6. FUTURE PREDICTIONS & INTERACTIVE SIMULATOR
# ---------------------------------------------------------
def render_forecast_panel():
    st.markdown("#### 📈 Time-Series Trend Forecast (2025–2030)")
    selected_cause_forecast = st.selectbox(
        "Select Injury Cause for Forecasting",
        sorted(df["Cause"].dropna().unique().tolist()),
        index=0,
    )
    selected_sev_forecast = st.selectbox(
        "Select Severity Level",
        sorted(df["Severity"].dropna().unique().tolist()),
        index=0,
    )

    sub_ts = (
        df[
            (df["Cause"] == selected_cause_forecast)
            & (df["Severity"] == selected_sev_forecast)
        ]
        .dropna(subset=["Data_value"])
        .groupby("Year")["Data_value"]
        .mean()
        .reset_index()
    )

    if len(sub_ts) >= 2:
        lr_ts = LinearRegression()
        lr_ts.fit(sub_ts[["Year"]], sub_ts["Data_value"])
        future_years = pd.DataFrame({"Year": list(range(2025, 2031))})
        future_years["Predicted_Value"] = np.maximum(
            0, lr_ts.predict(future_years[["Year"]])
        )

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=sub_ts["Year"],
                y=sub_ts["Data_value"],
                mode="lines+markers",
                name="Historical Mean (2000–2024)",
                line=dict(color="#0F766E", width=3),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=future_years["Year"],
                y=future_years["Predicted_Value"],
                mode="lines+markers",
                name="Forecast (2025–2030)",
                line=dict(color="#D97706", width=3, dash="dash"),
            )
        )
        fig_ts.update_layout(
            title=f"Projected Trend: {selected_cause_forecast} ({selected_sev_forecast})",
            xaxis_title="Year",
            yaxis_title="Average Data Value",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_ts, use_container_width=True)
        st.dataframe(future_years.round(2), use_container_width=True, hide_index=True)
    else:
        st.info("Not enough historical points for this combination to project a trend.")

def render_simulator_panel():
    st.markdown("#### 🤖 Interactive Outcome Severity Predictor")
    with st.form("severity_sim_form"):
        in_type = st.selectbox("Series Type", sorted(df["Type"].dropna().unique()))
        in_ind = st.selectbox("Indicator", sorted(df["Indicator"].dropna().unique()))
        in_cause = st.selectbox("Cause", sorted(df["Cause"].dropna().unique()))
        in_pop = st.selectbox("Population", sorted(df["Population"].dropna().unique()))
        in_age = st.selectbox("Age Group", sorted(df["Age"].dropna().unique()))
        in_val = st.number_input(
            "Indicator Data Value", min_value=0.0, max_value=50000.0, value=120.0
        )
        chosen_model = st.selectbox("Classifier Model", list(models.keys()), index=3)
        submitted = st.form_submit_button("Predict Injury Severity", use_container_width=True)

    if submitted:
        input_row = pd.DataFrame(
            [
                {
                    "Type": encoders["Type"].transform([str(in_type)])[0],
                    "Indicator": encoders["Indicator"].transform([str(in_ind)])[0],
                    "Cause": encoders["Cause"].transform([str(in_cause)])[0],
                    "Population": encoders["Population"].transform([str(in_pop)])[0],
                    "Age": encoders["Age"].transform([str(in_age)])[0],
                    "Data_value": float(in_val),
                }
            ]
        )
        input_scaled = scaler.transform(input_row)
        clf = models[chosen_model]
        pred_class = clf.predict(input_scaled)[0]
        pred_prob = clf.predict_proba(input_scaled)[0]

        label = "FATAL OUTCOME" if pred_class == 1 else "SERIOUS NON-FATAL OUTCOME"
        confidence = pred_prob[pred_class] * 100
        badge_color = "#E11D48" if pred_class == 1 else "#0F766E"

        st.markdown(
            f"""
            <div style="background:#FFFFFF; border-left:6px solid {badge_color}; padding:1rem; border-radius:10px; box-shadow:0 2px 8px rgba(0,0,0,0.08); margin-top:1rem;">
                <div style="font-size:0.8rem; color:#475569; font-weight:700;">PREDICTION RESULT ({chosen_model})</div>
                <div style="font-size:1.35rem; font-weight:800; color:{badge_color}; margin:0.25rem 0;">{label}</div>
                <div style="font-size:0.9rem; color:#134E4A;">Model Confidence: <strong>{confidence:.2f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

if selected in ["All Modules", "Future Predictions"]:
    st.markdown(
        '<div class="section-header">6. Future Predictions — 2025–2030 Trend Forecast & Severity Simulator</div>',
        unsafe_allow_html=True,
    )

    if is_mobile:
        render_forecast_panel()
        render_simulator_panel()
    else:
        f_cols = st.columns(2)
        with f_cols[0]:
            render_forecast_panel()
        with f_cols[1]:
            render_simulator_panel()
