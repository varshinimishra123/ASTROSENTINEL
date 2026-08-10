import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

class EnsembleAnomalyDetector:
    """Fuses LSTM Autoencoder reconstruction errors and Isolation Forest outlier scores."""
    
    def __init__(self, lstm_ae, iso_forest):
        """Initializes the ensemble with pre-trained base detectors.
        
        Parameters:
        - lstm_ae (LSTMAutoencoder): Trained PyTorch LSTM Autoencoder model.
        - iso_forest (IsolationForestDetector): Fitted Isolation Forest detector.
        """
        self.lstm_ae = lstm_ae
        self.iso_forest = iso_forest

    def _rolling_min_max_scale(self, scores, window=500):
        """Applies rolling Min-Max scaling to normalize scores into the [0, 1] range.
        
        This prevents gradual baseline drift from triggering false anomalies.
        Uses a causal rolling window to avoid future information leakage.
        
        Parameters:
        - scores (numpy.ndarray): 1D array of scores.
        - window (int): Size of the rolling window.
        
        Returns:
        - numpy.ndarray: Normalized scores.
        """
        scores_series = pd.Series(scores)
        r_min = scores_series.rolling(window=window, min_periods=1).min()
        r_max = scores_series.rolling(window=window, min_periods=1).max()
        
        scaled = (scores_series - r_min) / (r_max - r_min + 1e-6)
        return scaled.fillna(0.0).to_numpy()

    def _ewma_smooth(self, scores, span=10):
        """Applies Exponentially Weighted Moving Average (EWMA) smoothing to reduce high-frequency noise.
        
        Parameters:
        - scores (numpy.ndarray): 1D array of fused scores.
        - span (int): Decay factor parameter representing the window size for EWMA.
        
        Returns:
        - numpy.ndarray: Smoothed scores.
        """
        scores_series = pd.Series(scores)
        smoothed = scores_series.ewm(span=span, min_periods=1).mean()
        return smoothed.to_numpy()

    def compute_ensemble_score(self, x_windows, alpha=0.7, scale_window=500, ewma_span=10):
        """Fuses LSTM Autoencoder and Isolation Forest scores.
        
        The steps are:
        1. Obtain raw reconstruction errors (S_AE) and Isolation Forest anomaly scores (S_IF).
        2. Perform dynamic rolling Min-Max scaling to project both scores to [0, 1].
        3. Linear combination: S_final = alpha * S_AE + (1 - alpha) * S_IF.
        4. Smooth the combined score using EWMA.
        5. Establish dynamic thresholds using the sliding window stats and calculate flags.
        
        Parameters:
        - x_windows (DataLoader or Tensor or numpy.ndarray): Input sliding windows.
        - alpha (float): Weighting coefficient in [0, 1] for the LSTM Autoencoder.
        - scale_window (int): Size of the rolling window for dynamic normalization.
        - ewma_span (int): Span for the EWMA smoothing.
        
        Returns:
        - dict: Dictionary containing fused_score, smoothed_score, threshold, and anomaly_flag.
        """
        from src.utils import compute_dynamic_threshold

        # 1. Compute raw scores for LSTM Autoencoder (S_AE)
        device = next(self.lstm_ae.parameters()).device
        self.lstm_ae.eval()
        
        if isinstance(x_windows, DataLoader):
            # Evaluate using DataLoader (memory-efficient for large sequences)
            ae_errors = []
            windows_list = []
            with torch.no_grad():
                for batch in x_windows:
                    x = batch[0].to(device)
                    x_hat = self.lstm_ae(x)
                    err = self.lstm_ae.get_reconstruction_error(x, x_hat)
                    ae_errors.append(err.cpu().numpy())
                    windows_list.append(batch[0].numpy())
            S_AE = np.concatenate(ae_errors)
            x_windows_np = np.concatenate(windows_list)
        else:
            # Evaluate on directly passed Tensors or Numpy arrays
            if isinstance(x_windows, np.ndarray):
                x_windows_np = x_windows
                x_windows_tensor = torch.from_numpy(x_windows).float()
            else:
                x_windows_np = x_windows.cpu().numpy()
                x_windows_tensor = x_windows.float()
                
            ae_errors = []
            batch_size = 64
            num_samples = len(x_windows_tensor)
            with torch.no_grad():
                for i in range(0, num_samples, batch_size):
                    x = x_windows_tensor[i : i + batch_size].to(device)
                    x_hat = self.lstm_ae(x)
                    err = self.lstm_ae.get_reconstruction_error(x, x_hat)
                    ae_errors.append(err.cpu().numpy())
            S_AE = np.concatenate(ae_errors)
            
        # Compute raw scores for Isolation Forest (S_IF)
        S_IF = self.iso_forest.predict_score(x_windows_np)
        
        # 2. Normalize both score sequences using local rolling Min-Max scaling
        S_AE_norm = self._rolling_min_max_scale(S_AE, window=scale_window)
        S_IF_norm = self._rolling_min_max_scale(S_IF, window=scale_window)
        
        # 3. Fuse scores via linear interpolation
        S_final = alpha * S_AE_norm + (1 - alpha) * S_IF_norm
        
        # 4. Smooth fused score sequence
        S_smoothed = self._ewma_smooth(S_final, span=ewma_span)
        
        # 5. Compute dynamic thresholds (using rolling window mean & std + 3-sigma)
        thresholds = compute_dynamic_threshold(S_smoothed, window=scale_window, n_sigmas=3)
        
        # Anomaly flags: 1 if smoothed score exceeds threshold, 0 otherwise
        anomaly_flags = (S_smoothed > thresholds).astype(int)
        
        return {
            'fused_score': S_final,
            'smoothed_score': S_smoothed,
            'threshold': thresholds,
            'anomaly_flag': anomaly_flags,
            'ae_score_norm': S_AE_norm,
            'if_score_norm': S_IF_norm
        }
