import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import shap

class TelemetrySHAPExplainer:
    """Sensor-level explainability engine for LSTM Autoencoder anomaly scores using SHAP."""
    
    def __init__(self, model, background_windows):
        """Initializes the SHAP explainer with a reconstruction error wrapper.
        
        To explain the anomaly detection decisions, we wrap the model so that it outputs
        the scalar reconstruction error (anomaly score) for the final timestep of the window.
        SHAP then explains which input features contributed to increasing/decreasing this score.
        
        Parameters:
        - model (nn.Module): Trained LSTMAutoencoder model.
        - background_windows (torch.Tensor): Tensor of shape (B_bg, L, D) containing normal windows
                                             to serve as background reference distribution.
        """
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        
        # Wrap the model to output a single scalar reconstruction error at index L-1
        class ReconstructionErrorWrapper(nn.Module):
            def __init__(self, model):
                super(ReconstructionErrorWrapper, self).__init__()
                self.model = model
                
            def forward(self, x):
                x_hat = self.model(x)
                # Compute MSE at the final timestep of the window across the feature dimension
                # x shape: (B, L, D)
                # x_hat shape: (B, L, D)
                # Output shape: (B, 1)
                error = torch.mean((x[:, -1, :] - x_hat[:, -1, :]) ** 2, dim=-1)
                return error.unsqueeze(1)
                
        self.wrapper = ReconstructionErrorWrapper(model).to(self.device)
        self.background_windows = background_windows.to(self.device)
        
        # Initialize GradientExplainer (robust and stable for PyTorch LSTM models)
        self.explainer = shap.GradientExplainer(self.wrapper, self.background_windows)

    def explain_window(self, input_window):
        """Computes SHAP values explaining the anomaly score for a given window.
        
        Parameters:
        - input_window (torch.Tensor or numpy.ndarray): Input sequence window of shape (1, L, D) or (L, D).
        
        Returns:
        - numpy.ndarray: SHAP values of shape (L, D).
        """
        # Format input window to PyTorch Tensor of shape (1, L, D)
        if isinstance(input_window, np.ndarray):
            input_tensor = torch.from_numpy(input_window).float()
        else:
            input_tensor = input_window.clone().float()
            
        if len(input_tensor.shape) == 2:
            input_tensor = input_tensor.unsqueeze(0)
            
        input_tensor = input_tensor.to(self.device)
        
        # Compute raw SHAP values
        # GradientExplainer.shap_values returns a list of length 1 (since wrapper output dim is 1)
        shap_vals = self.explainer.shap_values(input_tensor)
        
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
            
        # Squeeze batch dimension (first dim) and output dimension (last dim) if they are of size 1
        if shap_vals.shape[0] == 1:
            shap_vals = shap_vals[0]
        if shap_vals.shape[-1] == 1:
            shap_vals = shap_vals[..., 0]
            
        return shap_vals

    def get_top_contributing_sensors(self, shap_values, sensor_names=None, top_k=5):
        """Aggregates absolute SHAP values along time dimension L to compute total feature contributions.
        
        Parameters:
        - shap_values (numpy.ndarray): SHAP values of shape (L, D).
        - sensor_names (list of str): List of length D containing sensor identifiers.
        - top_k (int): Number of top contributing sensors to return.
        
        Returns:
        - pandas.DataFrame: DataFrame ranking the top contributing sensors and their percentage contribution.
        """
        # Squeeze batch dimension if present
        if len(shap_values.shape) == 3:
            shap_values = shap_values[0]
            
        D = shap_values.shape[1]
        
        if sensor_names is None:
            sensor_names = [f"Sensor_{i}" for i in range(D)]
            
        # Aggregate absolute SHAP values across all time steps
        phi = np.sum(np.abs(shap_values), axis=0) # Shape: (D,)
        
        # Calculate percentage contributions
        total_phi = np.sum(phi)
        if total_phi > 1e-8:
            percentages = (phi / total_phi) * 100.0
        else:
            percentages = np.zeros_like(phi)
            
        # Compile results
        df = pd.DataFrame({
            'sensor': sensor_names,
            'importance': phi,
            'contribution_pct': percentages
        })
        
        # Sort and return top K
        df_ranked = df.sort_values(by='importance', ascending=False).head(top_k).reset_index(drop=True)
        return df_ranked

if __name__ == '__main__':
    print("="*60)
    print("RUNNING SHAP EXPLAINER SELF-TEST")
    print("="*60)
    
    # 1. Define dummy hyperparameters
    B_bg = 100
    L = 100
    D = 10
    
    # 2. Mock LSTM Autoencoder (simple linear projections to simulate AE output)
    class DummyLSTMAutoencoder(nn.Module):
        def __init__(self, input_dim, sequence_length):
            super(DummyLSTMAutoencoder, self).__init__()
            self.sequence_length = sequence_length
            self.input_dim = input_dim
            self.linear = nn.Linear(input_dim, input_dim)
            
        def forward(self, x):
            # Project each timestep linearly
            return self.linear(x)
            
        def get_reconstruction_error(self, x, x_hat):
            return torch.mean((x[:, -1, :] - x_hat[:, -1, :]) ** 2, dim=-1)
            
    model = DummyLSTMAutoencoder(D, L)
    
    # 3. Generate mock background and input data
    background_windows = torch.randn(B_bg, L, D)
    test_window = torch.randn(L, D)
    
    # 4. Instantiate explainer
    explainer = TelemetrySHAPExplainer(model, background_windows)
    print("SHAP Explainer initialized successfully.")
    
    # 5. Compute SHAP values
    shap_values = explainer.explain_window(test_window)
    print(f"Computed SHAP values shape: {shap_values.shape} (Expected: ({L}, {D}))")
    
    # Assertions
    assert shap_values.shape == (L, D), f"Expected shape ({L}, {D}) but got {shap_values.shape}"
    assert shap_values.shape[1] == D, "SHAP values feature dimension does not match D"
    print("Dimension assertions passed!")
    
    # 6. Rank top contributing sensors
    sensor_names = [f"Sensor_{i}" for i in range(D)]
    df_ranked = explainer.get_top_contributing_sensors(shap_values, sensor_names=sensor_names, top_k=3)
    print("\nTop Contributing Sensors:")
    print(df_ranked.to_string())
    
    print("\n" + "="*60)
    print("SHAP EXPLAINER SELF-TEST COMPLETED SUCCESSFULLY!")
    print("="*60)
