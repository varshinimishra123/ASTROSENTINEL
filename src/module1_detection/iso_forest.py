import numpy as np
from sklearn.ensemble import IsolationForest

class IsolationForestDetector:
    """Isolation Forest anomaly detector for sequence windows."""
    
    def __init__(self, n_estimators=100, contamination='auto', random_state=42):
        """Initializes the Isolation Forest wrapper.
        
        Parameters:
        - n_estimators (int): Number of base estimators in the ensemble.
        - contamination (float or str): Proportion of outliers in the dataset.
        - random_state (int): Seed for reproducibility.
        """
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
        self.min_score = 0.0
        self.max_score = 1.0

    def _extract_features(self, X_windows):
        """Extracts statistical summary features from each window to represent it as a flat vector.
        
        For a given window of shape (L, D), we compute:
        - Mean value along time-steps (shape: D)
        - Standard deviation along time-steps (shape: D)
        - Minimum value along time-steps (shape: D)
        - Maximum value along time-steps (shape: D)
        - Final/current value at target prediction step L-1 (shape: D)
        
        These are concatenated to form a feature vector of size 5*D.
        
        Parameters:
        - X_windows (numpy.ndarray): Sequence windows of shape (M, L, D).
        
        Returns:
        - numpy.ndarray: Feature matrix of shape (M, 5 * D).
        """
        means = np.mean(X_windows, axis=1)         # Shape: (M, D)
        stds = np.std(X_windows, axis=1)           # Shape: (M, D)
        mins = np.min(X_windows, axis=1)           # Shape: (M, D)
        maxs = np.max(X_windows, axis=1)           # Shape: (M, D)
        last_vals = X_windows[:, -1, :]            # Shape: (M, D)
        
        # Horizontally stack features
        features = np.hstack([means, stds, mins, maxs, last_vals])  # Shape: (M, 5 * D)
        return features

    def fit(self, X_windows):
        """Extracts statistical features from windows (M, L, D) and fits the Isolation Forest model.
        
        Also records the range of anomaly scores on the training set to perform scaling.
        
        Parameters:
        - X_windows (numpy.ndarray): Training windows of shape (M, L, D).
        """
        features = self._extract_features(X_windows)
        self.model.fit(features)
        
        # Calculate raw anomaly scores on training data
        # decision_function returns raw anomaly scores (lower = more anomalous).
        # We invert it so that higher scores correspond to higher anomaly status.
        raw_scores = -self.model.decision_function(features)
        self.min_score = raw_scores.min()
        self.max_score = raw_scores.max()

    def predict_score(self, X_windows):
        """Computes normalized anomaly scores in [0, 1] for the given sequence windows.
        
        Uses the min and max scores fitted during training to normalize the predictions.
        
        Parameters:
        - X_windows (numpy.ndarray): Windows of shape (M, L, D).
        
        Returns:
        - numpy.ndarray: 1D array of shape (M,) containing normalized anomaly scores in [0, 1].
        """
        features = self._extract_features(X_windows)
        raw_scores = -self.model.decision_function(features)
        
        # Normalize scores to [0, 1] based on train score range
        if self.max_score - self.min_score > 1e-6:
            norm_scores = (raw_scores - self.min_score) / (self.max_score - self.min_score)
            # Clip values to ensure strict [0, 1] range for out-of-distribution values
            norm_scores = np.clip(norm_scores, 0.0, 1.0)
        else:
            norm_scores = np.zeros_like(raw_scores)
            
        return norm_scores
