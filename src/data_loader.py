import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

class SMAPMSLDataLoader:
    """Data loading and preprocessing engine for the NASA SMAP and MSL anomaly datasets."""
    
    def __init__(self, config_path="config/config.yaml"):
        """Initializes the data loader and parses the configuration file."""
        from src.utils import load_config
        self.config = load_config(config_path)
        
        # Resolve data paths
        self.raw_dir = self.config['paths']['raw_data_dir']
        if not os.path.isabs(self.raw_dir):
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.raw_dir = os.path.join(base_dir, self.raw_dir)
            
        # Load ground truth labels
        csv_path = os.path.join(self.raw_dir, "labeled_anomalies.csv")
        if os.path.exists(csv_path):
            self.labels_df = pd.read_csv(csv_path)
            print(f"Loaded ground truth labels from {csv_path}")
        else:
            self.labels_df = None
            print(f"Warning: Ground truth labels file not found at {csv_path}")
            
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def load_channel_data(self, chan_id):
        """Loads train and test telemetry files for a given channel ID.
        
        Parameters:
        - chan_id (str): Spacecraft telemetry channel identifier (e.g. 'P-1').
        
        Returns:
        - tuple (train_data, test_data): NumPy arrays of shape (N, D).
        """
        train_path = os.path.join(self.raw_dir, "train", f"{chan_id}.npy")
        test_path = os.path.join(self.raw_dir, "test", f"{chan_id}.npy")
        
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Train dataset file not found for channel {chan_id} at {train_path}")
        if not os.path.exists(test_path):
            raise FileNotFoundError(f"Test dataset file not found for channel {chan_id} at {test_path}")
            
        train_data = np.load(train_path)
        test_data = np.load(test_path)
        
        return train_data, test_data

    def preprocess_channel_data(self, train_data, test_data):
        """Preprocesses the telemetry channels.
        
        Fits MinMaxScaler on column 0 of training data, and transforms column 0 of both train
        and test datasets. Leaves columns 1 to D-1 (command discrete channels) untouched.
        
        Parameters:
        - train_data (numpy.ndarray): Training data of shape (N_train, D).
        - test_data (numpy.ndarray): Testing data of shape (N_test, D).
        
        Returns:
        - tuple (train_scaled, test_scaled): Normalized NumPy arrays of shape (N, D).
        """
        train_scaled = train_data.copy().astype(np.float32)
        test_scaled = test_data.copy().astype(np.float32)
        
        # Fit scaler ONLY on column 0 of the training dataset
        train_col0 = train_data[:, [0]]
        self.scaler.fit(train_col0)
        
        # Transform column 0 of both train and test
        train_scaled[:, 0] = self.scaler.transform(train_col0).flatten()
        test_scaled[:, 0] = self.scaler.transform(test_data[:, [0]]).flatten()
        
        return train_scaled, test_scaled

    def create_sliding_windows(self, data, window_size=None, stride=None, batch_size=None, shuffle=False):
        """Generates sliding window tensors of shape (M, L, D) and returns a PyTorch DataLoader.
        
        Parameters:
        - data (numpy.ndarray): Sequence of shape (N, D).
        - window_size (int): Size of the sliding window L (defaults to config value).
        - stride (int): Stride of the window (defaults to config value).
        - batch_size (int): DataLoader batch size (defaults to config value).
        - shuffle (bool): Whether to shuffle the DataLoader.
        
        Returns:
        - torch.utils.data.DataLoader: PyTorch DataLoader containing windows.
        """
        if window_size is None:
            window_size = self.config['windowing']['window_size']
        if stride is None:
            stride = self.config['windowing']['stride']
        if batch_size is None:
            batch_size = self.config['module1']['batch_size']
            
        num_samples = len(data)
        if num_samples < window_size:
            raise ValueError(f"Data sequence length ({num_samples}) is shorter than window_size ({window_size}).")
            
        windows = []
        for i in range(0, num_samples - window_size + 1, stride):
            windows.append(data[i : i + window_size])
            
        windows_np = np.array(windows, dtype=np.float32)  # Shape: (M, L, D)
        tensor_data = torch.from_numpy(windows_np)
        
        dataset = TensorDataset(tensor_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
        return dataloader

    def get_anomaly_ranges(self, chan_id):
        """Retrieves ground truth anomaly sequences/ranges for a given channel ID.
        
        Parameters:
        - chan_id (str): Channel identifier.
        
        Returns:
        - list: List of lists containing start and end indices of anomalies, e.g. [[start, end], ...].
        """
        if self.labels_df is None:
            print("Warning: Labels dataframe is not loaded.")
            return []
            
        row = self.labels_df[self.labels_df['chan_id'] == chan_id]
        if row.empty:
            return []
            
        seq_str = row['anomaly_sequences'].values[0]
        return ast.literal_eval(seq_str)

    def get_anomaly_mask(self, chan_id, length):
        """Generates a binary sequence mask indicating anomaly time steps for evaluation.
        
        Parameters:
        - chan_id (str): Channel identifier.
        - length (int): Length of the sequence (e.g. test_data.shape[0]).
        
        Returns:
        - numpy.ndarray: 1D binary array where 1 indicates an anomaly and 0 indicates normal.
        """
        mask = np.zeros(length, dtype=np.int32)
        ranges = self.get_anomaly_ranges(chan_id)
        for start, end in ranges:
            mask[start : end + 1] = 1  # Inclusive range
        return mask
