# -*- coding: utf-8 -*-
"""
Created on Thu May 21 23:33:16 2026

@author: MUGISHA BENJAMIN
"""
# dashboard.py
# ============
# Interactive web dashboard for
# Hybrid AI-PID Battery Thermal Management System
# Run with: streamlit run dashboard.py

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from battery_model import (
    run_full_simulation,
    BatteryParams,
    load_drive_cycle,
    speed_to_current,
    simulate_no_control,
    simulate_pid,
    compute_ai_predictor,
    compute_ai_boost,
    simulate_hybrid
)

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Hybrid AI-PID Thermal Management",
    page_icon  = "🔋",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0A1628; }
    .metric-card {
        background: #132035;
        border-radius: 12px;
        padding: 16px;
        border: 1px solid #1E3A5F;
        text-align: center;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        margin: 8px 0;
    }
    .metric-label {
        font-size: 13px;
        color: #94A3B8;
    }
    .status-safe {
        color: #22C55E;
        font-weight: bold;
        font-size: 18px;
    }
    .status-warning {
        color: #F59E0B;
        font-weight: bold;
        font-size: 18px;
    }
    .status-danger {
        color: #EF4444;
        font-weight: bold;
        font-size: 18px;
    }
    .stAlert { border-radius: 8px; }
    div[data-testid="stSidebarContent"] {
        background: #0A1628;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — CONTROLS
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/battery.png", width=60)
    st.title("🔋 Simulation Controls")
    st.markdown("---")

    st.subheader("Drive Cycle")
    drive_cycle = st.selectbox(
        "Select drive cycle",
        ["WLTP (Highway + City)", "UDDS (City only)"],
        index=0
    )

    st.markdown("---")
    st.subheader("PID Parameters")
    Kp = st.slider("Kp — Proportional", 1.0,  100.0, 35.0, 1.0)
    Ki = st.slider("Ki — Integral",     0.01,   2.0,  0.1, 0.01)
    Kd = st.slider("Kd — Derivative",   0.0,   20.0,  10.0, 0.5)

    st.markdown("---")
    st.subheader("AI Parameters")
    T_threshold = st.slider("AI trigger threshold (°C)", 25.0, 40.0, 30.0, 0.5)
    boost_gain  = st.slider("Boost gain (W/°C)",          10.0, 80.0, 40.0, 5.0)
    lookahead   = st.slider("Prediction lookahead (s)",    5,    20,   15,   1)

    st.markdown("---")
    st.subheader("Display Options")
    show_no_control = st.checkbox("Show No Control",    value=True)
    show_pid        = st.checkbox("Show PID Only",      value=True)
    show_hybrid     = st.checkbox("Show Hybrid AI-PID", value=True)
    show_warning    = st.checkbox("Show 45°C Warning",  value=True)
    show_setpoint   = st.checkbox("Show 25°C Setpoint", value=True)
    show_ai_boost   = st.checkbox("Show AI Boost",      value=True)

    st.markdown("---")
    animate = st.checkbox("Animate simulation", value=False)
    run_btn = st.button("▶  Run Simulation", type="primary", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════

st.title("🔋 Hybrid AI-PID Predictive Thermal Management System")
st.markdown("**EV Battery Longevity Enhancement — Capstone Project Simulation Dashboard**")
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# RUN SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def get_cached_simulation(cycle, Kp, Ki, Kd, T_thr, b_gain, look):
    """Cache simulation results to avoid rerunning unnecessarily"""
    csv = 'WLTP_cycle.csv' if 'WLTP' in cycle else 'UDDS_cycle.csv'
    p   = BatteryParams()
    p.Kp          = Kp
    p.Ki          = Ki
    p.Kd          = Kd
    p.T_threshold = T_thr
    p.boost_gain  = b_gain
    p.lookahead   = look
    t, v = load_drive_cycle(csv)
    max_I = 160 if 'WLTP' in cycle else 80
    I     = speed_to_current(v, t, p, max_current=max_I)
    Tn   = simulate_no_control(I, t, p, cycle=cycle)
    Tp   = simulate_pid(I, t, p)
    Tpr  = compute_ai_predictor(I, p)
    Ab   = compute_ai_boost(Tpr, p)
    Th   = simulate_hybrid(I, t, Ab, p)
    m    = {
        'no_control': {
            'peak': float(np.max(Tn)),
            'above_45': int(np.sum(Tn>45)),
            'above_35': int(np.sum(Tn>35))},
        'pid_only': {
            'peak': float(np.max(Tp)),
            'above_45': int(np.sum(Tp>45)),
            'above_35': int(np.sum(Tp>35))},
        'hybrid': {
            'peak': float(np.max(Th)),
            'above_45': int(np.sum(Th>45)),
            'above_35': int(np.sum(Th>35))},
        'ai': {
            'active_steps': int(np.sum(Ab>0)),
            'max_boost': float(np.max(Ab)),
            'active_pct': float(100*np.sum(Ab>0)/len(t))}
    }
    return t, v, I, Tn, Tp, Th, Tpr, Ab, m

# Run on button press or first load
if run_btn or 'sim_results' not in st.session_state:
    with st.spinner("Running simulation..."):
        results = get_cached_simulation(
            drive_cycle, Kp, Ki, Kd,
            T_threshold, boost_gain, lookahead
        )
        st.session_state['sim_results'] = results
        st.success("Simulation complete!")

t, v, I_batt, T_none, T_pid, T_hybrid, T_pred, AI_boost, metrics = \
    st.session_state['sim_results']

# ═══════════════════════════════════════════════════════════════════════════════
# METRICS ROW
# ═══════════════════════════════════════════════════════════════════════════════

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">No Control Peak</div>
        <div class="metric-value" style="color:#EF4444">
            {metrics['no_control']['peak']:.1f}°C
        </div>
        <div class="metric-label">
            {metrics['no_control']['above_45']}s above 45°C
        </div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">PID Only Peak</div>
        <div class="metric-value" style="color:#F59E0B">
            {metrics['pid_only']['peak']:.1f}°C
        </div>
        <div class="metric-label">
            {metrics['pid_only']['above_45']}s above 45°C
        </div>
    </div>""", unsafe_allow_html=True)

with col3:
    color = "#22C55E" if metrics['hybrid']['above_45'] == 0 else "#F59E0B"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Hybrid AI-PID Peak</div>
        <div class="metric-value" style="color:{color}">
            {metrics['hybrid']['peak']:.1f}°C
        </div>
        <div class="metric-label">
            {metrics['hybrid']['above_45']}s above 45°C
        </div>
    </div>""", unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">AI Activation</div>
        <div class="metric-value" style="color:#14B8A6">
            {metrics['ai']['active_pct']:.1f}%
        </div>
        <div class="metric-label">
            Max boost: {metrics['ai']['max_boost']:.0f}W
        </div>
    </div>""", unsafe_allow_html=True)

with col5:
    improvement = metrics['no_control']['peak'] - metrics['hybrid']['peak']
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Improvement</div>
        <div class="metric-value" style="color:#22C55E">
            {improvement:.1f}°C
        </div>
        <div class="metric-label">reduction in peak temp</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TEMPERATURE COMPARISON CHART
# ═══════════════════════════════════════════════════════════════════════════════

st.subheader("📊 Battery Temperature — All 3 Scenarios")

fig_temp = go.Figure()

if show_no_control:
    fig_temp.add_trace(go.Scatter(
        x=t, y=T_none,
        name='No Control',
        line=dict(color='#EF4444', width=2),
        hovertemplate='Time: %{x}s<br>Temp: %{y:.1f}°C<extra>No Control</extra>'
    ))

if show_pid:
    fig_temp.add_trace(go.Scatter(
        x=t, y=T_pid,
        name='PID Only',
        line=dict(color='#378ADD', width=2),
        hovertemplate='Time: %{x}s<br>Temp: %{y:.1f}°C<extra>PID Only</extra>'
    ))

if show_hybrid:
    fig_temp.add_trace(go.Scatter(
        x=t, y=T_hybrid,
        name='Hybrid AI-PID',
        line=dict(color='#22C55E', width=2.5),
        hovertemplate='Time: %{x}s<br>Temp: %{y:.1f}°C<extra>Hybrid AI-PID</extra>'
    ))

if show_warning:
    fig_temp.add_hline(
        y=45, line_dash="dash",
        line_color="#EF4444", line_width=1,
        annotation_text="⚠ Warning 45°C",
        annotation_position="right"
    )

if show_setpoint:
    fig_temp.add_hline(
        y=25, line_dash="dash",
        line_color="#888780", line_width=1,
        annotation_text="Setpoint 25°C",
        annotation_position="right"
    )

# Highlight t=1500s
fig_temp.add_vline(
    x=1477, line_dash="dot",
    line_color="#F59E0B", line_width=1,
    annotation_text="Extra-high phase",
    annotation_position="top"
)

fig_temp.update_layout(
    template     = 'plotly_dark',
    paper_bgcolor= '#0A1628',
    plot_bgcolor = '#132035',
    xaxis_title  = 'Time (s)',
    yaxis_title  = 'Temperature (°C)',
    legend       = dict(
        orientation="h",
        yanchor="bottom", y=1.02,
        xanchor="right",  x=1
    ),
    height       = 420,
    hovermode    = 'x unified',
    margin       = dict(l=60, r=80, t=40, b=60)
)

st.plotly_chart(fig_temp, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SECOND ROW — DRIVE CYCLE AND AI BOOST
# ═══════════════════════════════════════════════════════════════════════════════

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("⚡ Speed and Battery Current")
    fig_sc = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=('Speed (km/h)', 'Battery Current (A)'),
        vertical_spacing=0.12
    )
    fig_sc.add_trace(go.Scatter(
        x=t, y=v,
        name='Speed',
        line=dict(color='#378ADD', width=1.5),
        hovertemplate='%{y:.1f} km/h<extra></extra>'
    ), row=1, col=1)
    fig_sc.add_trace(go.Scatter(
        x=t, y=I_batt,
        name='Current',
        line=dict(color='#EF4444', width=1.5),
        fill='tozeroy',
        fillcolor='rgba(239,68,68,0.15)',
        hovertemplate='%{y:.1f} A<extra></extra>'
    ), row=2, col=1)
    fig_sc.update_layout(
        template='plotly_dark',
        paper_bgcolor='#0A1628',
        plot_bgcolor='#132035',
        height=320,
        showlegend=False,
        margin=dict(l=60, r=20, t=40, b=40)
    )
    fig_sc.update_xaxes(title_text="Time (s)", row=2, col=1)
    st.plotly_chart(fig_sc, use_container_width=True)

with col_right:
    st.subheader("🤖 AI Predictor and Boost Signal")
    fig_ai = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=(
            'Predicted temperature 15s ahead (°C)',
            'AI boost cooling power (W)'
        ),
        vertical_spacing=0.12
    )
    fig_ai.add_trace(go.Scatter(
        x=t, y=T_pred,
        name='AI Prediction',
        line=dict(color='#7F77DD', width=1.5),
        hovertemplate='%{y:.1f}°C<extra></extra>'
    ), row=1, col=1)
    fig_ai.add_hline(
        y=30, line_dash="dash",
        line_color="#F59E0B", line_width=1,
        row=1, col=1
    )
    if show_ai_boost:
        fig_ai.add_trace(go.Scatter(
            x=t, y=AI_boost,
            name='AI Boost',
            line=dict(color='#14B8A6', width=1.5),
            fill='tozeroy',
            fillcolor='rgba(20,184,166,0.2)',
            hovertemplate='%{y:.0f}W<extra></extra>'
        ), row=2, col=1)
    fig_ai.update_layout(
        template='plotly_dark',
        paper_bgcolor='#0A1628',
        plot_bgcolor='#132035',
        height=320,
        showlegend=False,
        margin=dict(l=60, r=20, t=40, b=40)
    )
    fig_ai.update_xaxes(title_text="Time (s)", row=2, col=1)
    st.plotly_chart(fig_ai, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════════

st.subheader("📋 Quantitative Results Summary")

results_df = pd.DataFrame({
    'Scenario'       : ['No Control', 'PID Only', 'Hybrid AI-PID'],
    'Peak Temp (°C)' : [
        f"{metrics['no_control']['peak']:.1f}",
        f"{metrics['pid_only']['peak']:.1f}",
        f"{metrics['hybrid']['peak']:.1f}"
    ],
    'Above 45°C (s)' : [
        metrics['no_control']['above_45'],
        metrics['pid_only']['above_45'],
        metrics['hybrid']['above_45']
    ],
    'Above 35°C (s)' : [
        metrics['no_control']['above_35'],
        metrics['pid_only']['above_35'],
        metrics['hybrid']['above_35']
    ],
    'Result'         : ['❌ Dangerous', '⚠️ Improved', '✅ Best']
})

st.dataframe(
    results_df,
    use_container_width=True,
    hide_index=True
)

# ═══════════════════════════════════════════════════════════════════════════════
# STATUS BANNER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("---")
if metrics['hybrid']['above_45'] == 0:
    st.success(
        f"✅ Hybrid AI-PID maintains battery temperature below 45°C "
        f"for the entire {int(t[-1])}-second drive cycle. "
        f"Peak temperature: {metrics['hybrid']['peak']:.1f}°C — "
        f"within safe operating range."
    )
else:
    st.warning(
        f"⚠️ Hybrid AI-PID exceeded 45°C for "
        f"{metrics['hybrid']['above_45']} seconds. "
        f"Consider adjusting AI parameters."
    )

# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "**Hybrid AI-PID Predictive Thermal Management System** — "
    "Capstone Project | Mechanical Engineering / Mechatronics Technology | 2026"
)

