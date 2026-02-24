"""
Fault-Tolerant Real-Time Resource Allocation Framework
for Disaster Response and Critical Services in Mobile Cloud Platforms

Interactive Streamlit Dashboard

Author : Penchala Siva Prasanth Kasa
Paper  : "A Fault-Tolerant Real-Time Resource Allocation Framework for Disaster
          Response and Critical Services in Mobile Cloud Platforms"
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title  = "Disaster Response · Resource Allocation",
    page_icon   = "🚨",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ---------------------------------------------------------------------------
# Resolve paths so the app runs from any working directory
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.preprocessing  import (load_csv_data, preprocess_for_model,
                                 generate_demo_cases, get_resource_inventory)
from src.fault_tolerance import build_manager_from_inventory

# Optional heavy imports (graceful degradation)
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

try:
    import folium
    from streamlit_folium import st_folium
    FOLIUM_OK = True
except ImportError:
    FOLIUM_OK = False

try:
    from src.cnn_model    import train_cnn, evaluate_cnn
    from src.tabnet_model import (build_tabnet, train_tabnet,
                                   predict_tabnet, evaluate_tabnet,
                                   get_feature_importance, compute_resource_demand)
    ML_OK = True
except Exception:
    ML_OK = False

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    [data-testid="stSidebar"] { background: #0f172a; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    .metric-card {
        background: #1e293b; border-radius: 12px; padding: 18px 20px;
        border-left: 4px solid #3b82f6; margin-bottom: 8px;
    }
    .metric-card.red   { border-left-color: #ef4444; }
    .metric-card.amber { border-left-color: #f59e0b; }
    .metric-card.green { border-left-color: #22c55e; }
    .metric-val { font-size: 2rem; font-weight: 700; color: #f8fafc; }
    .metric-lbl { font-size: 0.8rem; color: #94a3b8; margin-top: 2px; }
    .alert-critical { background:#450a0a; border:1px solid #dc2626;
                      border-radius:8px; padding:10px 14px; margin:4px 0; }
    .alert-warning  { background:#451a03; border:1px solid #d97706;
                      border-radius:8px; padding:10px 14px; margin:4px 0; }
    .alert-info     { background:#0c1a2e; border:1px solid #2563eb;
                      border-radius:8px; padding:10px 14px; margin:4px 0; }
    .tag-high   { background:#dc2626; color:#fff; border-radius:4px;
                  padding:2px 8px; font-size:0.75rem; font-weight:600; }
    .tag-medium { background:#d97706; color:#fff; border-radius:4px;
                  padding:2px 8px; font-size:0.75rem; font-weight:600; }
    .tag-low    { background:#16a34a; color:#fff; border-radius:4px;
                  padding:2px 8px; font-size:0.75rem; font-weight:600; }
    h1, h2, h3 { color: #f1f5f9 !important; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
CSV_PATH = os.path.join(BASE_DIR, "synthetic_disaster_data.csv")

@st.cache_data(show_spinner=False)
def load_data():
    if os.path.exists(CSV_PATH):
        return load_csv_data(CSV_PATH)
    # Minimal fallback so the app still works without the CSV
    rng = np.random.default_rng(0)
    n = 200
    req_types = np.random.choice(['medical','food','water','rescue','shelter','infrastructure'], n)
    df = pd.DataFrame({
        'request_id':                   np.arange(1, n+1),
        'request_type':                 req_types,
        'user_reported_severity':       rng.integers(1, 6, n),
        'local_disaster_severity':      rng.integers(0, 11, n),
        'vulnerability_level':          rng.integers(0, 2, n),
        'number_of_affected_individuals': rng.integers(5, 101, n),
        'latitude':                     rng.uniform(8, 35, n),
        'longitude':                    rng.uniform(68, 97, n),
        'time_of_request':              pd.date_range('2024-01-01', periods=n, freq='h'),
        'time_since_disaster_hours':    rng.uniform(1, 48, n),
        'distance_to_resource_center_km': rng.uniform(5, 80, n),
        'priority_score':               rng.uniform(5, 25, n),
        'priority_label':               np.random.choice(['High','Medium','Low'], n),
    })
    return df

@st.cache_data(show_spinner=False)
def get_demo_cases():
    return generate_demo_cases(n=26)

@st.cache_data(show_spinner=False)
def get_preprocessed(_df):
    return preprocess_for_model(_df)

# ---------------------------------------------------------------------------
# ML model training (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def run_training(csv_path: str):
    if not ML_OK:
        return None
    try:
        import torch
        from sklearn.model_selection import train_test_split

        df  = load_csv_data(csv_path) if os.path.exists(csv_path) else load_data()
        pp  = preprocess_for_model(df)

        X_tr, X_val, y_tr, y_val = train_test_split(
            pp['X_train'], pp['y_train'], test_size=0.2, random_state=0
        )

        # CNN
        cnn_model, cnn_tr_loss, cnn_val_loss = train_cnn(
            X_tr, y_tr, X_val, y_val, epochs=30, batch=64
        )
        cnn_eval = evaluate_cnn(cnn_model, pp['X_test'], pp['y_test'])

        # TabNet / GBR
        tab_model = build_tabnet(pp['X_train'].shape[1])
        tab_model = train_tabnet(tab_model, pp['X_train'], pp['y_train'],
                                  pp['X_test'], pp['y_test'],
                                  max_epochs=60, patience=10)
        tab_eval  = evaluate_tabnet(tab_model, pp['X_test'], pp['y_test'])

        feat_imp  = get_feature_importance(tab_model, pp['feature_names'])

        return {
            'cnn_model':      cnn_model,
            'tab_model':      tab_model,
            'cnn_train_loss': cnn_tr_loss,
            'cnn_val_loss':   cnn_val_loss,
            'cnn_eval':       cnn_eval,
            'tab_eval':       tab_eval,
            'feat_imp':       feat_imp,
            'pp':             pp,
        }
    except Exception as e:
        st.warning(f"Model training skipped: {e}")
        return None

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🚨 Disaster Response")
    st.markdown("**Resource Allocation Framework**")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["📊 Overview Dashboard",
         "🗺️ Live Response Map",
         "📈 Analytics",
         "🤖 ML Models",
         "🛡️ Fault Tolerance"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Framework Components**")
    st.markdown("- CNN Feature Extraction")
    st.markdown("- TabNet Regressor")
    st.markdown("- Fault-Tolerant Allocator")
    st.markdown("- Real-Time Dashboard")
    st.markdown("---")
    st.markdown(
        "<small>Penchala Siva Prasanth Kasa<br>"
        "<a href='https://www.researchgate.net/publication/388491555' "
        "style='color:#60a5fa'>View Research Paper</a></small>",
        unsafe_allow_html=True,
    )

# Load data
df_raw   = load_data()
demo_df  = get_demo_cases()

# ============================================================================
# PAGE 1 — OVERVIEW DASHBOARD
# ============================================================================
if page == "📊 Overview Dashboard":
    st.markdown("## 🚨 Emergency Response Dashboard")
    st.markdown("Real-time overview of disaster management cases, priorities, and resources")

    # KPI metrics
    total_cases      = len(demo_df)
    critical_cases   = int((demo_df['priority'] == 'High').sum())
    deployed_teams   = 8
    critical_alerts  = 3

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-val'>{total_cases}</div>
            <div class='metric-lbl'>Total Reported Cases</div></div>""",
            unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card red'>
            <div class='metric-val'>{critical_cases}</div>
            <div class='metric-lbl'>Critical Emergencies</div></div>""",
            unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card green'>
            <div class='metric-val'>{deployed_teams}</div>
            <div class='metric-lbl'>Deployed Teams</div></div>""",
            unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class='metric-card amber'>
            <div class='metric-val'>{critical_alerts}</div>
            <div class='metric-lbl'>Critical Alerts</div></div>""",
            unsafe_allow_html=True)

    st.markdown("---")

    # Filters
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        priority_filter = st.multiselect(
            "Filter by Priority", ['High', 'Medium', 'Low'],
            default=['High', 'Medium', 'Low']
        )
    with fcol2:
        status_filter = st.multiselect(
            "Filter by Status",
            demo_df['status'].unique().tolist(),
            default=demo_df['status'].unique().tolist()
        )
    with fcol3:
        need_filter = st.multiselect(
            "Filter by Need",
            demo_df['need'].unique().tolist(),
            default=demo_df['need'].unique().tolist()
        )

    filtered = demo_df[
        demo_df['priority'].isin(priority_filter) &
        demo_df['status'].isin(status_filter) &
        demo_df['need'].isin(need_filter)
    ]

    # Case table
    display_cols = ['name', 'city', 'disaster_type', 'priority', 'status',
                    'need', 'number_of_affected_individuals', 'reported']
    display_labels = {
        'name': 'Reported By', 'city': 'Location', 'disaster_type': 'Disaster',
        'priority': 'Priority', 'status': 'Status', 'need': 'Needs',
        'number_of_affected_individuals': 'Affected', 'reported': 'Last Updated',
    }

    def colour_priority(val):
        colours = {'High': 'background-color:#450a0a; color:#fca5a5',
                   'Medium': 'background-color:#451a03; color:#fcd34d',
                   'Low': 'background-color:#052e16; color:#86efac'}
        return colours.get(val, '')

    def colour_status(val):
        colours = {
            'Critical':    'background-color:#450a0a; color:#fca5a5',
            'Moderate':    'background-color:#451a03; color:#fcd34d',
            'Stable':      'background-color:#052e16; color:#86efac',
            'In Progress': 'background-color:#1e1b4b; color:#a5b4fc',
            'Pending':     'background-color:#27272a; color:#d4d4d8',
            'Helped':      'background-color:#064e3b; color:#6ee7b7',
        }
        return colours.get(val, '')

    table_df = filtered[display_cols].rename(columns=display_labels)
    styled   = (table_df.style
                .applymap(colour_priority, subset=['Priority'])
                .applymap(colour_status,   subset=['Status']))

    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown(f"Showing **{len(filtered)}** of **{total_cases}** cases")

    # Pie charts
    if PLOTLY_OK:
        st.markdown("---")
        pc1, pc2 = st.columns(2)

        with pc1:
            st.markdown("#### Disaster Response Overview")
            status_counts = demo_df['status'].value_counts()
            fig = px.pie(
                values=status_counts.values,
                names=status_counts.index,
                color_discrete_sequence=px.colors.qualitative.Bold,
                hole=0.35,
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9', margin=dict(t=10, b=10),
                legend=dict(font=dict(color='#f1f5f9')),
            )
            st.plotly_chart(fig, use_container_width=True)

        with pc2:
            st.markdown("#### Impact by Area")
            city_counts = demo_df['city'].value_counts()
            fig2 = px.pie(
                values=city_counts.values,
                names=city_counts.index,
                color_discrete_sequence=px.colors.qualitative.Pastel,
                hole=0.35,
            )
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9', margin=dict(t=10, b=10),
                legend=dict(font=dict(color='#f1f5f9')),
            )
            st.plotly_chart(fig2, use_container_width=True)

# ============================================================================
# PAGE 2 — LIVE MAP
# ============================================================================
elif page == "🗺️ Live Response Map":
    st.markdown("## 🗺️ Real-Time Disaster Response Map")
    st.markdown("Interactive geospatial view of all active disaster incidents across India")

    if not FOLIUM_OK:
        st.error("Install `folium` and `streamlit-folium` to view the map.")
        st.info("Run: `pip install folium streamlit-folium`")
    else:
        map_col, info_col = st.columns([3, 1])

        with info_col:
            st.markdown("#### Map Legend")
            st.markdown("🔴 **High Priority** — Immediate intervention")
            st.markdown("🟠 **Medium Priority** — Monitor closely")
            st.markdown("🟢 **Low Priority** — Stable / Pending")
            st.markdown("---")

            priority_map_filter = st.multiselect(
                "Show priorities",
                ['High', 'Medium', 'Low'],
                default=['High', 'Medium', 'Low'],
                key='map_priority_filter',
            )

            st.markdown("---")
            st.markdown("#### Quick Stats")
            st.metric("Active Incidents", len(demo_df))
            st.metric("High Priority",    int((demo_df['priority']=='High').sum()))
            st.metric("States Affected",  demo_df['city'].nunique())

        with map_col:
            colour_map = {'High': 'red', 'Medium': 'orange', 'Low': 'green'}

            m = folium.Map(
                location=[20.5937, 78.9629],
                zoom_start=5,
                tiles='CartoDB dark_matter',
            )

            filtered_map = demo_df[demo_df['priority'].isin(priority_map_filter)]

            for _, row in filtered_map.iterrows():
                colour = colour_map.get(row['priority'], 'blue')
                popup_html = f"""
                <div style='font-family:sans-serif; min-width:200px'>
                  <b style='font-size:14px'>{row['name']}</b><br>
                  <hr style='margin:4px 0'>
                  <b>Priority:</b> {row['priority']}<br>
                  <b>Status:</b>   {row['status']}<br>
                  <b>Needs:</b>    {row['need']}<br>
                  <b>Location:</b> {row['city']}<br>
                  <b>Impact:</b>   {row['impact']}<br>
                  <b>Affected:</b> {row['number_of_affected_individuals']} persons<br>
                  <b>Reported:</b> {row['reported']}
                </div>"""

                folium.Marker(
                    location=[row['latitude'], row['longitude']],
                    popup=folium.Popup(popup_html, max_width=260),
                    tooltip=f"{row['name']} — {row['priority']}",
                    icon=folium.Icon(color=colour, icon='info-sign'),
                ).add_to(m)

            # Heatmap layer (optional)
            try:
                from folium.plugins import HeatMap
                heat_data = [[r['latitude'], r['longitude'],
                              3 if r['priority']=='High' else (2 if r['priority']=='Medium' else 1)]
                             for _, r in filtered_map.iterrows()]
                HeatMap(heat_data, radius=20, blur=15,
                        gradient={'0.3':'blue','0.6':'lime','0.9':'orange','1':'red'}).add_to(m)
            except Exception:
                pass

            st_folium(m, width=None, height=580, returned_objects=[])

# ============================================================================
# PAGE 3 — ANALYTICS
# ============================================================================
elif page == "📈 Analytics":
    st.markdown("## 📈 Disaster Analytics & Visualisations")

    if not PLOTLY_OK:
        st.error("Install `plotly` for visualisations.")
    else:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Request Distribution",
            "Severity vs Priority",
            "Severity Levels",
            "Response Times",
            "Feature Correlations",
        ])

        # ---- Tab 1: Request type distribution
        with tab1:
            st.markdown("#### Count of Requests by Type")
            req_counts = df_raw['request_type'].value_counts().reset_index()
            req_counts.columns = ['Request Type', 'Count']
            fig = px.bar(
                req_counts, x='Request Type', y='Count',
                color='Count',
                color_continuous_scale='Blues',
                text='Count',
            )
            fig.update_traces(textposition='outside')
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9', coloraxis_showscale=False,
                xaxis=dict(tickfont=dict(color='#f1f5f9'), title_font=dict(color='#f1f5f9')),
                yaxis=dict(tickfont=dict(color='#f1f5f9'), title_font=dict(color='#f1f5f9')),
            )
            st.plotly_chart(fig, use_container_width=True)

        # ---- Tab 2: Bubble — user severity vs priority score
        with tab2:
            st.markdown("#### User-Reported Severity vs Priority Score (Bubble = Affected Count)")
            sample = df_raw.sample(min(500, len(df_raw)), random_state=42)
            fig = px.scatter(
                sample,
                x='user_reported_severity',
                y='priority_score',
                size='number_of_affected_individuals',
                color='priority_label',
                color_discrete_map={'High':'#ef4444','Medium':'#f59e0b','Low':'#22c55e'},
                size_max=25,
                opacity=0.75,
                hover_data=['request_type', 'distance_to_resource_center_km'],
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9',
                legend=dict(font=dict(color='#f1f5f9')),
                xaxis=dict(tickfont=dict(color='#f1f5f9'), title_font=dict(color='#f1f5f9'),
                           gridcolor='#334155'),
                yaxis=dict(tickfont=dict(color='#f1f5f9'), title_font=dict(color='#f1f5f9'),
                           gridcolor='#334155'),
            )
            st.plotly_chart(fig, use_container_width=True)

        # ---- Tab 3: Local disaster severity histogram
        with tab3:
            st.markdown("#### Distribution of Local Disaster Severity Levels")
            fig = px.histogram(
                df_raw, x='local_disaster_severity',
                nbins=11, color_discrete_sequence=['#3b82f6'],
            )
            fig.update_layout(
                bargap=0.1,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9',
                xaxis=dict(tickfont=dict(color='#f1f5f9'), title_font=dict(color='#f1f5f9'),
                           gridcolor='#334155', title='Local Disaster Severity'),
                yaxis=dict(tickfont=dict(color='#f1f5f9'), title_font=dict(color='#f1f5f9'),
                           gridcolor='#334155', title='Number of Requests'),
            )
            st.plotly_chart(fig, use_container_width=True)

        # ---- Tab 4: Response time box plot
        with tab4:
            st.markdown("#### Response Time Distribution by Priority Level")
            fig = px.box(
                df_raw, x='priority_label', y='time_since_disaster_hours',
                color='priority_label',
                color_discrete_map={'High':'#ef4444','Medium':'#f59e0b','Low':'#22c55e'},
                points='outliers',
                category_orders={'priority_label': ['Low','Medium','High']},
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9', showlegend=False,
                xaxis=dict(tickfont=dict(color='#f1f5f9'), title='Priority Level',
                           title_font=dict(color='#f1f5f9'), gridcolor='#334155'),
                yaxis=dict(tickfont=dict(color='#f1f5f9'), title='Hours Since Disaster',
                           title_font=dict(color='#f1f5f9'), gridcolor='#334155'),
            )
            st.plotly_chart(fig, use_container_width=True)

        # ---- Tab 5: Correlation heatmap
        with tab5:
            st.markdown("#### Feature Correlation Heatmap")
            num_cols = [
                'user_reported_severity', 'local_disaster_severity',
                'vulnerability_level', 'number_of_affected_individuals',
                'distance_to_resource_center_km', 'time_since_disaster_hours',
                'priority_score',
            ]
            corr = df_raw[num_cols].corr()
            labels = [c.replace('_', ' ').title() for c in num_cols]

            fig = go.Figure(go.Heatmap(
                z=corr.values,
                x=labels, y=labels,
                colorscale='RdBu_r',
                zmin=-1, zmax=1,
                text=np.round(corr.values, 2),
                texttemplate='%{text}',
                textfont=dict(size=10),
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f1f5f9', height=500,
                xaxis=dict(tickfont=dict(color='#f1f5f9', size=9)),
                yaxis=dict(tickfont=dict(color='#f1f5f9', size=9)),
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE 4 — ML MODELS
# ============================================================================
elif page == "🤖 ML Models":
    st.markdown("## 🤖 CNN + TabNet Resource Allocation Models")

    st.info(
        "The framework uses a two-stage ML pipeline: "
        "**CNN** extracts hierarchical spatial features from tabular disaster data, "
        "then **TabNet** applies attention-based regression to predict priority scores "
        "and optimise resource allocation."
    )

    with st.expander("📐 CNN Architecture", expanded=False):
        st.markdown("""
**Input** → tabular row reshaped to 1-D tensor of shape `(1, n_features)`

| Layer            | Config                            | Output shape |
|------------------|-----------------------------------|-------------|
| Conv1D + BN + ReLU | 32 filters, kernel=3, pad=1    | (32, F)     |
| MaxPool1D          | kernel=2                        | (32, F/2)   |
| Conv1D + BN + ReLU | 64 filters, kernel=3, pad=1    | (64, F/2)   |
| MaxPool1D          | kernel=2                        | (64, F/4)   |
| Flatten            |                                 | (64·F/4,)   |
| FC + Dropout(0.3)  | 128 units, ReLU                 | (128,)      |
| FC (output)        | 64 units                        | (64,)       |

The 64-dim CNN feature vector is concatenated with the original features and fed to TabNet.
        """)

    with st.expander("📐 TabNet Architecture", expanded=False):
        st.markdown("""
**TabNet** processes features sequentially through multiple decision steps.
Each step applies a soft attention mask over features, directing the model
to the most informative attributes for that step.

Key hyperparameters used:
| Parameter | Value |
|-----------|-------|
| N_d (decision width) | 16 |
| N_a (attention width) | 16 |
| N_steps | 5 |
| γ (sparsity regularisation) | 1.5 |
| mask_type | entmax |

Feature importance = mean attention weight across all steps and samples.
        """)

    st.markdown("---")

    if not ML_OK:
        st.warning("ML libraries not fully available. Install `torch` and `pytorch-tabnet`.")
    else:
        if st.button("🚀 Train / Load Models", type="primary"):
            with st.spinner("Training CNN and TabNet — this takes ~30–60 seconds..."):
                results = run_training(CSV_PATH)

            if results:
                st.success("Models trained successfully!")

                r1, r2 = st.columns(2)
                cnn_e = results['cnn_eval']
                tab_e = results['tab_eval']

                with r1:
                    st.markdown("#### CNN Performance")
                    st.metric("MAE",  f"{cnn_e['mae']:.4f}")
                    st.metric("RMSE", f"{cnn_e['rmse']:.4f}")

                with r2:
                    st.markdown("#### TabNet Performance")
                    st.metric("MAE",  f"{tab_e['mae']:.4f}")
                    st.metric("RMSE", f"{tab_e['rmse']:.4f}")
                    st.metric("MAPE", f"{tab_e['mape']:.2f}%")

                if PLOTLY_OK:
                    st.markdown("---")
                    # Actual vs Predicted
                    preds   = tab_e['predictions']
                    actuals = tab_e['actuals']

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=actuals, y=preds, mode='markers',
                        marker=dict(color='#3b82f6', size=5, opacity=0.6),
                        name='Predictions',
                    ))
                    mn, mx = float(min(actuals.min(), preds.min())), float(max(actuals.max(), preds.max()))
                    fig.add_trace(go.Scatter(
                        x=[mn, mx], y=[mn, mx],
                        mode='lines',
                        line=dict(color='#ef4444', dash='dash', width=2),
                        name='Ideal Fit',
                    ))
                    fig.update_layout(
                        title='Actual vs Predicted Priority Score (TabNet)',
                        xaxis_title='Actual Severity Score',
                        yaxis_title='Predicted Severity Score',
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#f1f5f9',
                        legend=dict(font=dict(color='#f1f5f9')),
                        xaxis=dict(tickfont=dict(color='#f1f5f9'), gridcolor='#334155'),
                        yaxis=dict(tickfont=dict(color='#f1f5f9'), gridcolor='#334155'),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Feature importance bar chart
                    fi = results['feat_imp']
                    fi_df = pd.DataFrame(list(fi.items()), columns=['Feature','Importance'])
                    fi_df = fi_df.sort_values('Importance', ascending=True)
                    fi_df['Feature'] = fi_df['Feature'].str.replace('_', ' ').str.title()

                    fig2 = px.bar(
                        fi_df, x='Importance', y='Feature', orientation='h',
                        color='Importance', color_continuous_scale='Blues',
                        title='TabNet Feature Importance (Attention Weights)',
                    )
                    fig2.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#f1f5f9', coloraxis_showscale=False,
                        xaxis=dict(tickfont=dict(color='#f1f5f9'), gridcolor='#334155'),
                        yaxis=dict(tickfont=dict(color='#f1f5f9')),
                    )
                    st.plotly_chart(fig2, use_container_width=True)

                    # Training loss curves (CNN)
                    loss_df = pd.DataFrame({
                        'Epoch': range(1, len(results['cnn_train_loss']) + 1),
                        'Train Loss': results['cnn_train_loss'],
                        'Val Loss':   results['cnn_val_loss'],
                    })
                    fig3 = px.line(
                        loss_df, x='Epoch', y=['Train Loss', 'Val Loss'],
                        title='CNN Training & Validation Loss',
                        color_discrete_map={'Train Loss':'#3b82f6','Val Loss':'#f59e0b'},
                    )
                    fig3.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#f1f5f9',
                        legend=dict(font=dict(color='#f1f5f9')),
                        xaxis=dict(tickfont=dict(color='#f1f5f9'), gridcolor='#334155'),
                        yaxis=dict(tickfont=dict(color='#f1f5f9'), gridcolor='#334155'),
                    )
                    st.plotly_chart(fig3, use_container_width=True)
            else:
                st.error("Model training failed. Check library installations.")
        else:
            st.markdown(
                "Click **Train / Load Models** to train the CNN + TabNet pipeline "
                "on the synthetic disaster dataset and view performance metrics."
            )

# ============================================================================
# PAGE 5 — FAULT TOLERANCE
# ============================================================================
elif page == "🛡️ Fault Tolerance":
    st.markdown("## 🛡️ Fault-Tolerant Resource Management")
    st.markdown(
        "Continuous monitoring of resource availability with automatic fallback "
        "activation, shortage alerts, and dynamic reallocation."
    )

    # Initialise manager in session state
    if 'ft_manager' not in st.session_state:
        inv = get_resource_inventory()
        st.session_state.ft_manager = build_manager_from_inventory(inv)

    mgr = st.session_state.ft_manager
    report = mgr.get_status_report()

    # Action buttons
    ac1, ac2, ac3, ac4 = st.columns(4)
    with ac1:
        if st.button("⚡ Simulate Demand Surge", use_container_width=True):
            new_alerts = mgr.simulate_demand_surge(multiplier=2.5)
            st.warning(f"{len(new_alerts)} new alert(s) generated.")
    with ac2:
        if st.button("🔄 Trigger Replenishment", use_container_width=True):
            mgr.replenish_all(pct=0.35)
            st.success("Resources replenished by 35%.")
    with ac3:
        if st.button("🔔 Run Health Check", use_container_width=True):
            alerts = mgr.check_and_alert()
            if alerts:
                st.warning(f"{len(alerts)} issue(s) detected.")
            else:
                st.success("All resources within normal limits.")
    with ac4:
        if st.button("🔁 Reset Inventory", use_container_width=True):
            inv = get_resource_inventory()
            st.session_state.ft_manager = build_manager_from_inventory(inv)
            st.info("Inventory reset to initial state.")

    st.markdown("---")

    # Summary KPIs
    summary = report['summary']
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Resource Types", summary['total_resources'])
    with k2:
        st.metric("⚠️ Depleted",  summary['depleted_count'])
    with k3:
        st.metric("🔶 Low Stock", summary['low_count'])
    with k4:
        st.metric("🚨 Critical Alerts", summary['critical_alerts'])

    # Resource status table
    st.markdown("#### Resource Inventory Status")
    res_rows = report['resources']
    if res_rows:
        res_df = pd.DataFrame(res_rows)

        def status_colour(val):
            c = {'Available':'#22c55e','Low':'#f59e0b','Depleted':'#ef4444',
                 'Redirected':'#a855f7'}
            return f'color:{c.get(val,"#f1f5f9")}'

        styled_res = (res_df[['name','available','unit','deployed','utilisation','remaining_pct','status']]
                      .rename(columns={'name':'Resource','available':'Available',
                                       'unit':'Unit','deployed':'Deployed',
                                       'utilisation':'Utilisation %',
                                       'remaining_pct':'Remaining %',
                                       'status':'Status'})
                      .style.applymap(status_colour, subset=['Status']))
        st.dataframe(styled_res, use_container_width=True, hide_index=True)

    # Progress bars
    st.markdown("#### Resource Level Indicators")
    for res in res_rows:
        pct = res['remaining_pct'] / 100
        colour = '🟢' if pct > 0.4 else ('🟡' if pct > 0.2 else '🔴')
        st.markdown(f"**{colour} {res['name']}** — {res['available']} {res['unit']} remaining")
        st.progress(max(0.0, min(1.0, pct)))

    # Alerts panel
    st.markdown("---")
    st.markdown("#### Active Alerts")
    alerts = [a for a in report['alerts'] if not a['resolved']]
    if not alerts:
        st.success("✅ No active alerts — all systems operating normally.")
    else:
        for alert in alerts[-10:]:
            css_class = {'CRITICAL':'alert-critical','WARNING':'alert-warning'}.get(alert['level'],'alert-info')
            icon = {'CRITICAL':'🚨','WARNING':'⚠️','INFO':'ℹ️'}.get(alert['level'],'ℹ️')
            st.markdown(
                f"<div class='{css_class}'>{icon} <b>[{alert['level']}]</b> "
                f"<b>{alert['resource']}</b> — {alert['message']}"
                f"<br><small>{alert['timestamp']}</small></div>",
                unsafe_allow_html=True,
            )

    # Fallback log
    if report['fallback_log']:
        st.markdown("---")
        st.markdown("#### Fallback Activation Log")
        for entry in report['fallback_log']:
            st.markdown(f"<div class='alert-info'>🔀 {entry}</div>", unsafe_allow_html=True)

    # Resource allocation simulator
    st.markdown("---")
    st.markdown("#### Live Resource Allocation Simulator")
    sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(4)
    with sim_col1:
        sim_resource  = st.selectbox("Resource", list(get_resource_inventory().keys()))
    with sim_col2:
        sim_amount    = st.number_input("Amount", min_value=1, max_value=1000, value=50)
    with sim_col3:
        sim_priority  = st.selectbox("Priority", ['High', 'Medium', 'Low'])
    with sim_col4:
        sim_request_id = st.number_input("Request ID", min_value=1, value=1)

    if st.button("📦 Allocate Resources", type="primary"):
        result = mgr.allocate(sim_resource, sim_amount, sim_request_id, sim_priority)
        if result['success']:
            if result.get('fallback'):
                st.warning(
                    f"✅ Allocated {result['allocated']} units via **fallback** "
                    f"from '{result.get('fallback_source','')}' "
                    f"(primary '{result.get('primary','')}' was insufficient)."
                )
            else:
                st.success(f"✅ Successfully allocated **{result['allocated']}** units of {sim_resource}.")
        else:
            st.error(f"❌ Allocation failed: {result.get('reason','Insufficient resources')}")

        # Refresh report
        report  = mgr.get_status_report()
        res_rows = report['resources']

# ============================================================================
# Footer
# ============================================================================
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#64748b; font-size:0.8rem; padding:10px'>"
    "Penchala Siva Prasanth Kasa · "
    "Fault-Tolerant Real-Time Resource Allocation Framework for Disaster Response · "
    "<a href='https://www.researchgate.net/publication/388491555' "
    "style='color:#3b82f6'>Research Paper</a>"
    "</div>",
    unsafe_allow_html=True,
)
