import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    """LSTM Autoencoder for reconstruction-based anomaly detection on sliding window sequences."""
    
    def __init__(self, input_dim, sequence_length, latent_dim=32, hidden_dim=64):
        """Initializes the LSTM Autoencoder architecture.
        
        Parameters:
        - input_dim (int): Number of telemetry features D.
        - sequence_length (int): Sliding window length L (usually 100).
        - latent_dim (int): Compression layer size z.
        - hidden_dim (int): Number of units in LSTM layers.
        """
        super(LSTMAutoencoder, self).__init__()
        self.sequence_length = sequence_length
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        
        # Encoder: 2-layer stacked LSTM
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )
        # Fully connected layer to map LSTM hidden state to latent space z
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)
        
        # Fully connected layer to project latent space z back to hidden dimension
        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        
        # Decoder: 2-layer stacked LSTM
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )
        # Project decoder hidden representation back to input telemetry dimensions D
        self.output_fc = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        """Forward pass of the LSTM Autoencoder.
        
        Parameters:
        - x (torch.Tensor): Input window of shape (B, L, D).
        
        Returns:
        - torch.Tensor: Reconstructed window of shape (B, L, D).
        """
        # Encoder: Pass window through 2-layer LSTM
        lstm_out, _ = self.encoder_lstm(x)
        
        # Compress the final hidden representation to latent space z
        # shape of lstm_out: (B, L, hidden_dim)
        last_hidden = lstm_out[:, -1, :] # shape: (B, hidden_dim)
        z = self.encoder_fc(last_hidden) # shape: (B, latent_dim)
        
        # Decoder: Project z and repeat sequence_length times
        dec_in = self.decoder_fc(z) # shape: (B, hidden_dim)
        dec_in_repeated = dec_in.unsqueeze(1).repeat(1, self.sequence_length, 1) # shape: (B, L, hidden_dim)
        
        # Pass repeated sequence through 2-layer LSTM
        dec_out, _ = self.decoder_lstm(dec_in_repeated) # shape: (B, L, hidden_dim)
        
        # Project back to input D dimensions
        x_hat = self.output_fc(dec_out) # shape: (B, L, D)
        
        return x_hat

    def get_reconstruction_error(self, x, x_hat):
        """Computes the reconstruction error (MSE) per-window at the target prediction timestep.
        
        In spacecraft telemetry, the anomaly evaluation is targeted at the final timestep
        of the sliding window (the 'current' time step).
        
        Parameters:
        - x (torch.Tensor): Raw input windows of shape (B, L, D).
        - x_hat (torch.Tensor): Reconstructed windows of shape (B, L, D).
        
        Returns:
        - torch.Tensor: 1D tensor of shape (B,) representing the MSE at the last timestep.
        """
        # Mean Squared Error computed over all D telemetry features for the last step (index L-1)
        # x[:, -1, :] shape: (B, D)
        # x_hat[:, -1, :] shape: (B, D)
        error = torch.mean((x[:, -1, :] - x_hat[:, -1, :]) ** 2, dim=-1) # shape: (B,)
        return error
