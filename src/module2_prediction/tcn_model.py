import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class Chomp1d(nn.Module):
    """Utility block to slice off padding on the right end of a 1D tensor to maintain causal order."""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """Causal, dilated 1D convolutional block with residual connection."""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        """Initializes a temporal block.
        
        Structure:
        Dilated Conv1D -> Chomp1D -> BatchNorm1D -> ReLU -> Dropout ->
        Dilated Conv1D -> Chomp1D -> BatchNorm1D -> ReLU -> Dropout ->
        Residual addition
        """
        super(TemporalBlock, self).__init__()
        
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.bn1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.bn2, self.relu2, self.dropout2
        )
        
        # Residual connection using a 1x1 convolution if the channel sizes differ
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu_out = nn.ReLU()
        
    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu_out(out + res)

class TCNForecaster(nn.Module):
    """Temporal Convolutional Network (TCN) for univariate anomaly score forecasting."""
    
    def __init__(self, lookback_history=100, forecast_horizon=50, num_channels=[32, 64, 128], kernel_size=3, dropout=0.2):
        """Initializes the TCN model.
        
        Parameters:
        - lookback_history (int): History lookback length K (typically 100).
        - forecast_horizon (int): Forecasting steps H (typically 50).
        - num_channels (list of int): Output channels in successive temporal blocks.
        - kernel_size (int): Size of the convolution kernel.
        - dropout (float): Dropout probability.
        """
        super(TCNForecaster, self).__init__()
        self.lookback_history = lookback_history
        self.forecast_horizon = forecast_horizon
        
        # Build TCN stacked temporal blocks with exponential dilations: d = 1, 2, 4, 8...
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = 1 if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            layers.append(
                TemporalBlock(
                    in_channels, out_channels, kernel_size,
                    stride=1, dilation=dilation_size, padding=padding, dropout=dropout
                )
            )
            
        self.tcn = nn.Sequential(*layers)
        # Final fully connected layer to map latent space to forecasting horizon shape (B, H)
        self.fc = nn.Linear(num_channels[-1], forecast_horizon)

    def forward(self, x):
        """Forward pass of the forecaster.
        
        Parameters:
        - x (torch.Tensor): Lookback anomaly scores of shape (B, K) or (B, 1, K).
        
        Returns:
        - torch.Tensor: Forecasted scores of shape (B, H).
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(1) # Add channel dimension: (B, 1, K)
            
        tcn_out = self.tcn(x) # Shape: (B, num_channels[-1], K)
        
        # Extract features at the final time-step of the lookback sequence (causal state)
        last_step_out = tcn_out[:, :, -1] # Shape: (B, num_channels[-1])
        
        # Project to forecasting horizon
        forecast = self.fc(last_step_out) # Shape: (B, H)
        return forecast

def create_forecasting_dataset(anomaly_scores, lookback=100, horizon=50):
    """Converts a 1D sequence of scores into supervised input-target pairs.
    
    Parameters:
    - anomaly_scores (numpy.ndarray): 1D array of scores.
    - lookback (int): Lookback history length K.
    - horizon (int): Forecast horizon length H.
    
    Returns:
    - tuple (X, Y): Inputs of shape (M, K) and Targets of shape (M, H).
    """
    X = []
    Y = []
    n_samples = len(anomaly_scores)
    
    for i in range(n_samples - lookback - horizon + 1):
        x_i = anomaly_scores[i : i + lookback]
        y_i = anomaly_scores[i + lookback : i + lookback + horizon]
        X.append(x_i)
        Y.append(y_i)
        
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

class Module2Trainer:
    """Trainer class for training and saving the TCN Forecasting model."""
    
    def __init__(self, model, lr=0.001, weight_decay=1e-5, device=None):
        """Initializes the trainer.
        
        Parameters:
        - model (TCNForecaster): TCNForecaster PyTorch model.
        - lr (float): Learning rate.
        - weight_decay (float): L2 regularization multiplier.
        - device (torch.device): CPU or GPU.
        """
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.MSELoss()

    def train_epoch(self, dataloader):
        """Executes a single epoch of training."""
        self.model.train()
        epoch_loss = 0.0
        
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            y_pred = self.model(x_batch)
            loss = self.criterion(y_pred, y_batch)
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item() * x_batch.size(0)
            
        return epoch_loss / len(dataloader.dataset)

    def fit(self, train_loader, epochs=25, save_path="models/tcn_forecaster.pth"):
        """Fits the model to training data over multiple epochs.
        
        Saves the best model weights to the specified save_path.
        """
        # Ensure target models directory exists
        if os.path.dirname(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
        print(f"Training TCN model on {self.device}...")
        best_loss = float('inf')
        
        for epoch in range(1, epochs + 1):
            avg_loss = self.train_epoch(train_loader)
            print(f"Epoch {epoch}/{epochs} | Training MSE Loss: {avg_loss:.6f}")
            
            # Checkpoint the model weights if loss decreases
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(self.model.state_dict(), save_path)
                
        print(f"TCN training completed. Best loss: {best_loss:.6f}. Model weights saved to {save_path}.")

if __name__ == '__main__':
    print("="*60)
    print("RUNNING TCN FORECASTER SELF-TEST")
    print("="*60)
    
    # 1. Generate synthetic 1D anomaly score sequence
    np.random.seed(42)
    scores = np.random.uniform(0.1, 0.3, size=500)
    # Inject some anomaly peaks
    scores[150:180] = np.random.uniform(0.6, 0.9, size=30)
    scores[320:340] = np.random.uniform(0.5, 0.8, size=20)
    
    lookback = 100
    horizon = 50
    
    # 2. Build dataset
    X_np, Y_np = create_forecasting_dataset(scores, lookback=lookback, horizon=horizon)
    print(f"Supervised Inputs shape X:  {X_np.shape} (Expected: (351, 100))")
    print(f"Supervised Targets shape Y: {Y_np.shape} (Expected: (351, 50))")
    
    assert X_np.shape == (351, 100), "Inputs shape mismatch"
    assert Y_np.shape == (351, 50), "Targets shape mismatch"
    print("Dataset shape assertions passed!")
    
    # 3. Create DataLoader
    tensor_x = torch.from_numpy(X_np)
    tensor_y = torch.from_numpy(Y_np)
    dataset = TensorDataset(tensor_x, tensor_y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 4. Initialize model
    model = TCNForecaster(lookback_history=lookback, forecast_horizon=horizon, num_channels=[32, 64])
    print("\nTCNForecaster model initialized successfully.")
    
    # Test dummy forward pass
    dummy_input = torch.randn(4, lookback) # Batch size of 4
    dummy_out = model(dummy_input)
    print(f"Dummy forward pass output shape: {dummy_out.shape} (Expected: (4, 50))")
    assert dummy_out.shape == (4, 50), "Forward pass output shape mismatch"
    print("Forward pass shape assertions passed!")
    
    # 5. Test Trainer Loop (2 epochs)
    print("\n--- Training model for 2 epochs ---")
    trainer = Module2Trainer(model, lr=0.005)
    test_weights_path = "models/tcn_forecaster_test.pth"
    trainer.fit(dataloader, epochs=2, save_path=test_weights_path)
    
    # Clean up test model weights
    if os.path.exists(test_weights_path):
        os.remove(test_weights_path)
        print("Cleaned up test model weights.")
        
    print("\n" + "="*60)
    print("TCN FORECASTER SELF-TEST COMPLETED SUCCESSFULLY!")
    print("="*60)
