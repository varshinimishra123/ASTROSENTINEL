import os
import random
import yaml
import numpy as np
import pandas as pd
import torch

def set_seed(seed=42):
    """Sets random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed}")

def load_config(config_path="config/config.yaml"):
    """Loads configuration parameters from a YAML file.
    
    If the file is not found at the given path, it attempts to find it
    relative to the workspace root.
    """
    if not os.path.exists(config_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        alt_path = os.path.join(base_dir, config_path)
        if os.path.exists(alt_path):
            config_path = alt_path
        else:
            raise FileNotFoundError(f"Configuration file not found at {config_path} or {alt_path}")
            
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def compute_dynamic_threshold(scores, window=100, n_sigmas=3):
    """Computes a dynamic rolling anomaly threshold.
    
    The threshold is calculated at each step as:
    threshold = mean(scores_window) + n_sigmas * std(scores_window)
    
    Parameters:
    - scores (array-like): 1D array/sequence of anomaly scores.
    - window (int): Sliding window size.
    - n_sigmas (float): Standard deviation multiplier.
    
    Returns:
    - numpy.ndarray: Dynamic thresholds corresponding to each step.
    """
    scores_series = pd.Series(scores)
    # Causal rolling window to prevent leakage from future time-steps in threshold calculation
    rolling_mean = scores_series.rolling(window=window, min_periods=1).mean()
    rolling_std = scores_series.rolling(window=window, min_periods=1).std().fillna(0.0)
    
    thresholds = rolling_mean + n_sigmas * rolling_std
    return thresholds.to_numpy()
