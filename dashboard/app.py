import os
import sys
import numpy as np
import pandas as pd
import torch
import joblib
import streamlit as st

# Ensure repo root is in python path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(repo_root)

from src.data_loader import SMAPMSLDataLoader
from src.module1_detection.lstm_ae import LSTMAutoencoder
from src.module1_detection.iso_forest import IsolationForestDetector
from src.module1_detection.ensemble import EnsembleAnomalyDetector
from src.module2_prediction.tcn_model import TCNForecaster
from src.xai.shap_explainer import TelemetrySHAPExplainer
from src.alerts.health_engine import SubsystemHealthEngine

from dashboard.components import (
    plot_telemetry_stream,
    plot_anomaly_scores,
    plot_forecast_trajectory,
    plot_shap_contributions
)

# 1. Custom CSS styling for premium dark UI
st.set_page_config(page_title="AstroSentinel Diagnostic Dashboard", layout="wide")

st.markdown("""
    <style>
    /* Premium dark dashboard body */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Header title style */
    .header-title {
        background: linear-gradient(135deg, #00d2ff 0%, #ff007f 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 20px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    
    /* Glassmorphism metric cards */
    .metric-card {
        background: rgba(17, 24, 39, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 15px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 15px;
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 255, 255, 0.15);
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        margin-top: 6px;
    }
    .metric-label {
        font-size: 11px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.2px;
    }
    
    /* Custom subheader styling */
    h3 {
        color: #38bdf8 !important;
        font-weight: 600 !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        padding-bottom: 8px;
    }
    
    /* Streamlit Tabs text color */
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 16px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Caching loaders for quick playback rendering
@st.cache_resource
def load_checkpoints(channel_id, raw_dir, models_dir):
    """Loads all model checkpoints for the selected channel."""
    # Find D (telemetry features) dynamically
    test_path = os.path.join(raw_dir, "test", f"{channel_id}.npy")
    test_data = np.load(test_path)
    input_dim = test_data.shape[1]
    
    # 1. Load LSTM Autoencoder
    lstm_ae = LSTMAutoencoder(input_dim=input_dim, sequence_length=100, latent_dim=32, hidden_dim=64)
    lstm_ae.load_state_dict(torch.load(os.path.join(models_dir, "lstm_autoencoder.pth"), map_location=torch.device('cpu')))
    lstm_ae.eval()
    
    # 2. Load Isolation Forest
    if_detector = joblib.load(os.path.join(models_dir, "iso_forest.joblib"))
    
    # 3. Load TCN Forecaster
    tcn_model = TCNForecaster(lookback_history=100, forecast_horizon=100, num_channels=[32, 64, 128])
    tcn_model.load_state_dict(torch.load(os.path.join(models_dir, "tcn_forecaster.pth"), map_location=torch.device('cpu')))
    tcn_model.eval()
    
    return lstm_ae, if_detector, tcn_model, input_dim

@st.cache_resource
def get_shap_explainer(_model, _train_scaled):
    """Initializes and caches the SHAP explainer."""
    # Build reference background dataset (first 100 training windows)
    loader = SMAPMSLDataLoader()
    train_loader_inference = loader.create_sliding_windows(_train_scaled, shuffle=False)
    background_list = []
    total_samples = 0
    for batch in train_loader_inference:
        background_list.append(batch[0])
        total_samples += batch[0].size(0)
        if total_samples >= 100:
            break
    background_windows = torch.cat(background_list, dim=0)[:100]
    return TelemetrySHAPExplainer(_model, background_windows)

def get_sensor_names(num_features):
    """Generates names for the telemetry parameters."""
    names = ["Continuous Sensor Value"]
    for i in range(1, num_features):
        names.append(f"Command Channel {i}")
    return names

def generate_alert_log(flags, scores, window_size):
    """Scans anomaly triggers and compiles a subsystem alert log history."""
    alerts = []
    in_alert = False
    
    # We pad the beginning of sequence with 0s to align index
    for i, flag in enumerate(flags):
        timestep = i + window_size - 1
        score = scores[i]
        
        if flag == 1 and not in_alert:
            # Entered warning/critical range
            severity = "CRITICAL" if score >= 0.70 else "WARNING"
            alerts.append({
                'Step': timestep,
                'Alert Event': f"Subsystem alert triggered: {severity} anomaly threshold exceeded",
                'Severity': severity,
                'Telemetry Score': f"{score:.4f}"
            })
            in_alert = True
        elif flag == 0 and in_alert:
            # Recovered
            alerts.append({
                'Step': timestep,
                'Alert Event': "Telemetry baseline restored: subsystem health NORMAL",
                'Severity': "INFO",
                'Telemetry Score': f"{score:.4f}"
            })
            in_alert = False
            
    # Sort descending by step
    df = pd.DataFrame(alerts)
    if not df.empty:
        df = df.sort_values(by='Step', ascending=False).reset_index(drop=True)
    return df

def main():
    # Render main dashboard title
    st.markdown('<div class="header-title">AstroSentinel Spacecraft Diagnostics Dashboard</div>', unsafe_allow_html=True)
    
    # Init directory configs
    loader_temp = SMAPMSLDataLoader()
    raw_dir = loader_temp.raw_dir
    models_dir = loader_temp.config['paths']['models_dir']
    processed_dir = loader_temp.config['paths']['processed_dir']
    
    # 3. Sidebar Navigation & Overrides
    st.sidebar.markdown("### Subsystem Settings")
    channel_id = st.sidebar.selectbox("Select Spacecraft Channel", ["P-1", "S-1", "E-1"])
    
    # Verify model presence
    ae_path = os.path.join(models_dir, "lstm_autoencoder.pth")
    if_path = os.path.join(models_dir, "iso_forest.joblib")
    tcn_path = os.path.join(models_dir, "tcn_forecaster.pth")
    
    if not (os.path.exists(ae_path) and os.path.exists(if_path) and os.path.exists(tcn_path)):
        st.sidebar.warning(f"Checkpoints for {channel_id} are not trained yet.")
        if st.sidebar.button(f"Train {channel_id} Models Now"):
            with st.spinner(f"Running training orchestrator for {channel_id} (please wait ~1 min)..."):
                import subprocess
                cmd = ["python", "train.py", "--channel", channel_id, "--epochs_ae", "10", "--epochs_tcn", "15"]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    st.sidebar.success("Training complete! Reloading...")
                    st.rerun()
                else:
                    st.sidebar.error(f"Training failed: {result.stderr}")
        st.stop()
        
    # Load channel checkpoints and scaling parameters
    lstm_ae, if_detector, tcn_model, num_features = load_checkpoints(channel_id, raw_dir, models_dir)
    
    # Load dataset
    train_raw, test_raw = loader_temp.load_channel_data(channel_id)
    train_scaled, test_scaled = loader_temp.preprocess_channel_data(train_raw, test_raw)
    
    # Load pre-computed ensemble scores
    scores_csv = os.path.join(processed_dir, f"{channel_id}_scores.csv")
    if os.path.exists(scores_csv):
        scores_df = pd.read_csv(scores_csv)
        test_S_final = scores_df['smoothed_score'].to_numpy()
        test_thresholds = scores_df['threshold'].to_numpy()
        test_flags = scores_df['anomaly_flag'].to_numpy()
    else:
        # Fallback: compute scores in real-time if scores file is missing
        st.info("Re-calculating ensemble scores...")
        test_loader = loader_temp.create_sliding_windows(test_scaled, shuffle=False)
        ensemble = EnsembleAnomalyDetector(lstm_ae, if_detector)
        test_results = ensemble.compute_ensemble_score(test_loader, alpha=0.7)
        test_S_final = test_results['smoothed_score']
        test_thresholds = test_results['threshold']
        test_flags = test_results['anomaly_flag']
        
    # Slider navigation playback (start at index 200 to ensure full lookback)
    st.sidebar.markdown("### Playback Navigation")
    current_step = st.sidebar.slider(
        "Select Time step", 
        200, 
        len(test_raw) - 1, 
        1500, # Default playback point
        step=10
    )
    
    # Threshold overrides for alerting logic
    st.sidebar.markdown("### Threshold Controls")
    warn_override = st.sidebar.slider("Warning Threshold Override", 0.10, 0.90, 0.45, 0.05)
    crit_override = st.sidebar.slider("Critical Threshold Override", 0.10, 0.90, 0.70, 0.05)
    
    # Forecast horizon controller
    st.sidebar.markdown("### Forecast Settings")
    forecast_horizon = st.sidebar.slider("Forecast Horizon Steps (H)", 10, 100, 50, 10)
    
    # Resolve index in scores array (scores align with test data starting at index L-1)
    window_size = 100
    idx = current_step - window_size + 1
    
    current_score = float(test_S_final[idx])
    
    # Extract lookback for TCN prediction (last 100 scores)
    lookback_scores = test_S_final[idx - 100 + 1 : idx + 1]
    lookback_tensor = torch.from_numpy(lookback_scores).float().unsqueeze(0)
    
    # Predict future failure trajectory
    with torch.no_grad():
        tcn_forecast = tcn_model(lookback_tensor).squeeze(0).numpy()[:forecast_horizon]
        
    # Evaluate health status using SubsystemHealthEngine
    health_config = {'alerts': {'warn_threshold': warn_override, 'critical_threshold': crit_override}}
    health_results = SubsystemHealthEngine.assess_health(current_score, tcn_forecast, health_config)
    
    status = health_results['status']
    risk_index = health_results['risk_index']
    lead_time = health_results['lead_time_to_failure']
    
    # 4. Top Header Badges (Custom HTML widget layout)
    col1, col2, col3, col4 = st.columns(4)
    
    # Health Badge Styling
    status_colors = {'NORMAL': '#10b981', 'WARNING': '#f59e0b', 'CRITICAL': '#ef4444'}
    status_bg = {'NORMAL': 'rgba(16, 185, 129, 0.1)', 'WARNING': 'rgba(245, 158, 11, 0.1)', 'CRITICAL': 'rgba(239, 68, 68, 0.1)'}
    status_color = status_colors[status]
    
    with col1:
        st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid {status_color}; background: {status_bg[status]};">
                <div class="metric-label">System Health Status</div>
                <div class="metric-value" style="color: {status_color};">{status}</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid #ffd166;">
                <div class="metric-label">Telemetry Anomaly Score</div>
                <div class="metric-value" style="color: #ffd166;">{current_score:.4f}</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid #ff007f;">
                <div class="metric-label">Forecasted Peak Risk</div>
                <div class="metric-value" style="color: #ff007f;">{risk_index:.4f}</div>
            </div>
        """, unsafe_allow_html=True)
        
    with col4:
        lead_time_str = f"{lead_time} steps" if lead_time is not None else "SAFE"
        lead_time_color = "#ef4444" if lead_time is not None else "#10b981"
        st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid {lead_time_color};">
                <div class="metric-label">Est. Time-to-Failure</div>
                <div class="metric-value" style="color: {lead_time_color};">{lead_time_str}</div>
            </div>
        """, unsafe_allow_html=True)
        
    # 5. Core Content Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Live Telemetry Stream", 
        "🔮 Failure Forecasting", 
        "🧠 Diagnostics & Explanations", 
        "📋 Alert History & Logs"
    ])
    
    # Calculate scroll range for time series display (previous 400 steps)
    scroll_start = max(0, current_step - 400)
    scroll_end = current_step + 1
    
    time_slice = np.arange(scroll_start, scroll_end)
    raw_slice = test_raw[scroll_start:scroll_end, 0] # Continuous sensor readings
    
    # Align flags (flags index = step index - window_size + 1)
    flag_slice = np.zeros(len(time_slice))
    for idx_t, t in enumerate(time_slice):
        if t >= window_size - 1:
            flag_slice[idx_t] = test_flags[t - window_size + 1]
            
    # TAB 1: Live Telemetry & Module 1 Anomaly Detection
    with tab1:
        st.markdown("### Telemetry Stream Monitor")
        fig_telemetry = plot_telemetry_stream(time_slice, raw_slice, flag_slice)
        st.plotly_chart(fig_telemetry, width="stretch")
        
        st.markdown("### Ensemble Anomaly Score vs Dynamic Threshold")
        # Extract scores slice
        scores_slice = np.zeros(len(time_slice))
        thresholds_slice = np.zeros(len(time_slice))
        for idx_t, t in enumerate(time_slice):
            if t >= window_size - 1:
                scores_slice[idx_t] = test_S_final[t - window_size + 1]
                thresholds_slice[idx_t] = test_thresholds[t - window_size + 1]
                
        fig_scores = plot_anomaly_scores(time_slice, scores_slice, thresholds_slice, flag_slice)
        st.plotly_chart(fig_scores, width="stretch")
        
    # TAB 2: Module 2 Failure Forecasting & Trend Analysis
    with tab2:
        st.markdown("### TCN Score Forecast & Risk Projection")
        # History is the last 100 anomaly scores leading up to playback index t
        history_scores = test_S_final[max(0, idx - 100) : idx + 1]
        fig_forecast = plot_forecast_trajectory(
            current_step=current_step, 
            history=history_scores, 
            prediction_horizon=tcn_forecast,
            warn_thresh=warn_override,
            crit_thresh=crit_override
        )
        st.plotly_chart(fig_forecast, width="stretch")
        st.info("The prediction engine uses a Temporal Convolutional Network (TCN) to project the future failure trajectory of the anomaly score based on past score lookback history.")
        
    # TAB 3: Root Cause Explanation (SHAP Sensor Contributions)
    with tab3:
        st.markdown("### Root Cause Diagnostic Engine (SHAP)")
        st.write("Extract explanations for why the Autoencoder flagged the anomaly at this time step by calculating feature importance contributions.")
        
        run_xai = st.button("Run Diagnostic Explanation at Selected Timestep")
        
        if run_xai:
            with st.spinner("Executing SHAP diagnostic engine..."):
                # Load explainer
                shap_explainer = get_shap_explainer(lstm_ae, train_scaled)
                # Slice input window ending at current time step
                window_input = test_scaled[current_step - window_size + 1 : current_step + 1]
                
                # Compute SHAP values
                shap_values = shap_explainer.explain_window(window_input)
                sensor_names = get_sensor_names(num_features)
                
                # Ranks features
                df_ranked = shap_explainer.get_top_contributing_sensors(shap_values, sensor_names=sensor_names, top_k=6)
                
                # Plot
                fig_shap = plot_shap_contributions(df_ranked['sensor'].tolist(), df_ranked['contribution_pct'].tolist())
                st.plotly_chart(fig_shap, width="stretch")
                
                st.markdown("#### Diagnostic Summary Table:")
                st.dataframe(df_ranked, width="stretch")
        else:
            st.info("Click the 'Run Diagnostic Explanation' button above to explain the system state at the current time step.")
            
    # TAB 4: Subsystem Alert History & System Logs
    with tab4:
        st.markdown("### Subsystem Historical Alerts Timeline")
        
        # We generate logs based on overridden warning and critical thresholds
        overridden_flags = (test_S_final >= warn_override).astype(int)
        alert_logs_df = generate_alert_log(overridden_flags, test_S_final, window_size)
        
        if alert_logs_df is not None and not alert_logs_df.empty:
            # Highlight warning/critical rows using Streamlit formatting
            def highlight_severity(row):
                severity = row['Severity']
                if severity == 'CRITICAL':
                    return ['background-color: rgba(239, 68, 68, 0.2)'] * len(row)
                elif severity == 'WARNING':
                    return ['background-color: rgba(245, 158, 11, 0.2)'] * len(row)
                return [''] * len(row)
                
            st.dataframe(alert_logs_df.style.apply(highlight_severity, axis=1), width="stretch")
        else:
            st.success("No alerts recorded. Subsystem baseline is healthy.")
            
        st.markdown("### Live System Execution Log Output")
        log_content = f"""
[INFO] {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} - Initializing AstroSentinel Diagnostic Dashboard...
[INFO] {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} - Loaded checkpoint weights for subsystem {channel_id}.
[INFO] {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} - Playback synchronized at step {current_step}.
[INFO] {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} - Current anomaly score = {current_score:.6f}.
[INFO] {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} - Forecasted Peak Risk index = {risk_index:.6f}.
[INFO] {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} - System health evaluated as {status}.
"""
        st.text_area("Console Logs", log_content, height=180)

if __name__ == '__main__':
    main()
