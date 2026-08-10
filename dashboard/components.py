import numpy as np
import pandas as pd
import plotly.graph_objects as go

def plot_telemetry_stream(time, raw_data, flags):
    """Plots the raw telemetry time-series with anomalous points highlighted in red.
    
    Parameters:
    - time (numpy.ndarray): 1D array of time steps.
    - raw_data (numpy.ndarray): 1D array of telemetry values.
    - flags (numpy.ndarray): 1D array of anomaly flags (0 or 1).
    """
    fig = go.Figure()
    
    # 1. Main Telemetry Line (Sleek Cyan)
    fig.add_trace(go.Scatter(
        x=time,
        y=raw_data,
        mode='lines',
        name='Telemetry Value',
        line=dict(color='#00d2ff', width=1.5),
        hovertemplate='Time: %{x}<br>Value: %{y:.4f}<extra></extra>'
    ))
    
    # 2. Highlighted Anomaly Points (Alert Red)
    anomaly_indices = np.where(flags == 1)[0]
    if len(anomaly_indices) > 0:
        fig.add_trace(go.Scatter(
            x=time[anomaly_indices],
            y=raw_data[anomaly_indices],
            mode='markers',
            name='Anomaly Trigger',
            marker=dict(color='#ff4b4b', size=6, symbol='circle'),
            hovertemplate='Time: %{x}<br>Anomaly Value: %{y:.4f}<extra></extra>'
        ))
        
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Telemetry Step'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Sensor Value'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        height=380
    )
    return fig

def plot_anomaly_scores(time, scores, threshold, flags):
    """Plots the smoothed ensemble score vs the dynamic anomaly threshold.
    
    Parameters:
    - time (numpy.ndarray): 1D array of time steps.
    - scores (numpy.ndarray): 1D array of anomaly scores.
    - threshold (numpy.ndarray): 1D array of dynamic threshold boundaries.
    - flags (numpy.ndarray): 1D array of anomaly flags.
    """
    fig = go.Figure()
    
    # 1. Dynamic Threshold Line (Sleek Orange-Red dashed)
    fig.add_trace(go.Scatter(
        x=time,
        y=threshold,
        mode='lines',
        name='Dynamic Threshold (3-Sigma)',
        line=dict(color='#ff9e00', width=1.5, dash='dash'),
        hovertemplate='Threshold: %{y:.4f}<extra></extra>'
    ))
    
    # 2. Ensemble Score Line (Gold)
    fig.add_trace(go.Scatter(
        x=time,
        y=scores,
        mode='lines',
        name='Ensemble Score',
        line=dict(color='#ffd166', width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 209, 102, 0.05)',
        hovertemplate='Ensemble Score: %{y:.4f}<extra></extra>'
    ))
    
    # Highlight anomalous regions (shaded transparent red vertical bands)
    # To do this efficiently, we group contiguous anomaly regions
    anomaly_runs = []
    in_run = False
    start_run = None
    
    for i, flag in enumerate(flags):
        if flag == 1 and not in_run:
            start_run = time[i]
            in_run = True
        elif flag == 0 and in_run:
            anomaly_runs.append((start_run, time[i-1]))
            in_run = False
    if in_run:
        anomaly_runs.append((start_run, time[-1]))
        
    # Add rectangular shapes for anomaly intervals
    shapes = []
    for start, end in anomaly_runs:
        shapes.append(dict(
            type="rect",
            xref="x",
            yref="paper",
            x0=start,
            y0=0,
            x1=end,
            y1=1,
            fillcolor="rgba(255, 75, 75, 0.15)",
            opacity=0.8,
            layer="below",
            line_width=0,
        ))
        
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Telemetry Step'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Normalized Score [0, 1]'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        shapes=shapes,
        height=380
    )
    return fig

def plot_forecast_trajectory(current_step, history, prediction_horizon, warn_thresh=0.45, crit_thresh=0.70):
    """Plots the historical anomaly score leading directly into the forecasted future trajectory.
    
    Parameters:
    - current_step (int): The current index of telemetry playback.
    - history (numpy.ndarray): 1D array of past anomaly scores.
    - prediction_horizon (numpy.ndarray): 1D array of forecasted anomaly scores.
    """
    fig = go.Figure()
    
    # Build time axes
    history_time = np.arange(current_step - len(history), current_step)
    future_time = np.arange(current_step, current_step + len(prediction_horizon))
    
    # 1. Historical Anomaly Score (Gold line)
    fig.add_trace(go.Scatter(
        x=history_time,
        y=history,
        mode='lines',
        name='Historical Anomaly Score',
        line=dict(color='#ffd166', width=2),
        hovertemplate='Step: %{x}<br>Score: %{y:.4f}<extra></extra>'
    ))
    
    # 2. Predicted Trajectory (Glowing Magenta dashed)
    # We join history and future by making future start from the last step of history
    extended_future_time = np.insert(future_time, 0, history_time[-1])
    extended_future_scores = np.insert(prediction_horizon, 0, history[-1])
    
    fig.add_trace(go.Scatter(
        x=extended_future_time,
        y=extended_future_scores,
        mode='lines',
        name='Forecasted Trajectory (TCN)',
        line=dict(color='#ff007f', width=2.5, dash='dash'),
        fill='tozeroy',
        fillcolor='rgba(255, 0, 127, 0.05)',
        hovertemplate='Future Step: %{x}<br>Predicted Risk: %{y:.4f}<extra></extra>'
    ))
    
    # 3. Horizontal Warning & Critical Threshold Lines
    fig.add_trace(go.Scatter(
        x=np.concatenate([history_time, future_time]),
        y=np.full(len(history_time) + len(future_time), warn_thresh),
        mode='lines',
        name='Warning Threshold',
        line=dict(color='rgba(255, 158, 0, 0.35)', width=1, dash='dot'),
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=np.concatenate([history_time, future_time]),
        y=np.full(len(history_time) + len(future_time), crit_thresh),
        mode='lines',
        name='Critical Threshold',
        line=dict(color='rgba(255, 75, 75, 0.35)', width=1, dash='dot'),
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Telemetry Step'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Score', range=[0, 1.05]),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        height=380
    )
    return fig

def plot_shap_contributions(sensor_names, shap_values):
    """Plots a horizontal bar chart showing the relative sensor contributions to the anomaly score.
    
    Parameters:
    - sensor_names (list of str): Ranked list of sensor names.
    - shap_values (list of float): Ranked percentage contribution or absolute SHAP values.
    """
    fig = go.Figure()
    
    # Plotly horizontal bar chart (bars go from bottom to top, so we reverse lists to show highest at the top)
    fig.add_trace(go.Bar(
        x=list(reversed(shap_values)),
        y=list(reversed(sensor_names)),
        orientation='h',
        marker=dict(
            color=list(reversed(shap_values)),
            colorscale='Tealrose', # Premium color transition (Cyan-ish to pinkish)
            line=dict(color='rgba(255, 255, 255, 0.1)', width=1)
        ),
        hovertemplate='Sensor: %{y}<br>Contribution: %{x:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title='Contribution (%)'),
        yaxis=dict(showgrid=False),
        height=300
    )
    return fig
