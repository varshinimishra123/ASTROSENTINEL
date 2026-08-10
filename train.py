import os
import argparse
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

from src.utils import set_seed, load_config
from src.data_loader import SMAPMSLDataLoader
from src.module1_detection.lstm_ae import LSTMAutoencoder
from src.module1_detection.iso_forest import IsolationForestDetector
from src.module1_detection.ensemble import EnsembleAnomalyDetector
from src.module2_prediction.tcn_model import TCNForecaster, create_forecasting_dataset, Module2Trainer

def main():
    parser = argparse.ArgumentParser(description="AstroSentinel End-to-End Orchestrator")
    parser.add_argument("--channel", type=str, default="P-1", help="Spacecraft channel ID (e.g. P-1)")
    parser.add_argument("--epochs_ae", type=int, default=None, help="Number of training epochs for LSTM-AE")
    parser.add_argument("--epochs_tcn", type=int, default=None, help="Number of training epochs for TCN Forecaster")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    # 1. Set seed
    set_seed(args.seed)

    # 2. Load Config
    config = load_config("config/config.yaml")
    
    # Resolve hyperparams from config
    epochs_ae = args.epochs_ae if args.epochs_ae is not None else config['module1']['epochs']
    epochs_tcn = args.epochs_tcn if args.epochs_tcn is not None else config['module2']['epochs']
    
    latent_dim = config['module1']['latent_dim']
    batch_size = config['module1']['batch_size']
    lr_ae = config['module1']['lr']
    alpha = config['module1']['ensemble_alpha']
    
    window_size = config['windowing']['window_size']
    stride = config['windowing']['stride']
    
    models_dir = config['paths']['models_dir']
    os.makedirs(models_dir, exist_ok=True)
    
    print("="*60)
    print(f"ASTROSENTINEL PIPELINE TRAINING: CHANNEL {args.channel}")
    print("="*60)
    
    # 3. Load & Preprocess Data
    print("\n--- Step 1: Loading & Normalizing Data ---")
    loader = SMAPMSLDataLoader()
    train_raw, test_raw = loader.load_channel_data(args.channel)
    train_scaled, test_scaled = loader.preprocess_channel_data(train_raw, test_raw)
    
    print(f"Train sequence length: {train_raw.shape[0]}")
    print(f"Test sequence length:  {test_raw.shape[0]}")
    print(f"Features (D):          {train_raw.shape[1]}")
    
    # 4. Train LSTM Autoencoder
    print("\n--- Step 2: Training LSTM Autoencoder ---")
    input_dim = train_scaled.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    lstm_ae = LSTMAutoencoder(
        input_dim=input_dim, 
        sequence_length=window_size, 
        latent_dim=latent_dim, 
        hidden_dim=64
    ).to(device)
    
    train_loader = loader.create_sliding_windows(
        train_scaled, 
        window_size=window_size, 
        stride=stride, 
        batch_size=batch_size, 
        shuffle=True
    )
    
    optimizer = optim.Adam(lstm_ae.parameters(), lr=lr_ae)
    criterion = nn.MSELoss()
    
    lstm_ae.train()
    for epoch in range(1, epochs_ae + 1):
        epoch_loss = 0.0
        for batch in train_loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            x_hat = lstm_ae(x)
            loss = criterion(x_hat, x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
        epoch_loss /= len(train_loader.dataset)
        print(f"Epoch {epoch}/{epochs_ae} | Training Loss: {epoch_loss:.6f}")
        
    ae_save_path = os.path.join(models_dir, "lstm_autoencoder.pth")
    torch.save(lstm_ae.state_dict(), ae_save_path)
    print(f"LSTM Autoencoder weights saved to {ae_save_path}")
    
    # 5. Fit Isolation Forest
    print("\n--- Step 3: Fitting Isolation Forest ---")
    # Collect all sliding windows for training dataset
    train_loader_inference = loader.create_sliding_windows(
        train_scaled, 
        window_size=window_size, 
        stride=stride, 
        batch_size=batch_size, 
        shuffle=False
    )
    
    windows_list = []
    for batch in train_loader_inference:
        windows_list.append(batch[0].numpy())
    X_train_windows = np.concatenate(windows_list)
    
    if_detector = IsolationForestDetector(n_estimators=100, random_state=args.seed)
    if_detector.fit(X_train_windows)
    
    if_save_path = os.path.join(models_dir, "iso_forest.joblib")
    joblib.dump(if_detector, if_save_path)
    print(f"Isolation Forest detector checkpoint saved to {if_save_path}")
    
    # 6. Instantiate Ensemble & Run Inference
    print("\n--- Step 4: Extracting Ensemble Anomaly Scores ---")
    ensemble = EnsembleAnomalyDetector(lstm_ae, if_detector)
    
    # Obtain sequential train & test smoothed anomaly scores
    # Scale window set to 500 by default
    train_results = ensemble.compute_ensemble_score(
        train_loader_inference, 
        alpha=alpha, 
        scale_window=500, 
        ewma_span=10
    )
    train_S_final = train_results['smoothed_score']
    
    test_loader = loader.create_sliding_windows(
        test_scaled, 
        window_size=window_size, 
        stride=stride, 
        batch_size=batch_size, 
        shuffle=False
    )
    test_results = ensemble.compute_ensemble_score(
        test_loader, 
        alpha=alpha, 
        scale_window=500, 
        ewma_span=10
    )
    test_S_final = test_results['smoothed_score']
    test_flags = test_results['anomaly_flag']
    test_thresholds = test_results['threshold']
    
    # Save scores and outputs for downstream dashboard use
    scores_save_path = os.path.join(config['paths']['processed_dir'], f"{args.channel}_scores.csv")
    os.makedirs(os.path.dirname(scores_save_path), exist_ok=True)
    pd.DataFrame({
        'smoothed_score': test_S_final,
        'threshold': test_thresholds,
        'anomaly_flag': test_flags
    }).to_csv(scores_save_path, index=False)
    print(f"Ensemble anomaly scores saved to {scores_save_path}")

    # 7. Train Module 2 Forecasting Model
    print("\n--- Step 5: Training TCN Forecaster ---")
    # We train the forecaster to predict up to H=100 steps into the future.
    # This allows us to evaluate forecast accuracy at multiple sub-horizons (10, 50, 100).
    forecast_horizon = 100
    lookback = config['module2']['lookback_history']
    lr_tcn = config['module2']['lr']
    
    X_train_forecast, Y_train_forecast = create_forecasting_dataset(
        train_S_final, 
        lookback=lookback, 
        horizon=forecast_horizon
    )
    X_test_forecast, Y_test_forecast = create_forecasting_dataset(
        test_S_final, 
        lookback=lookback, 
        horizon=forecast_horizon
    )
    
    print(f"Forecasting train dataset shape: {X_train_forecast.shape}")
    
    tensor_x_train = torch.from_numpy(X_train_forecast)
    tensor_y_train = torch.from_numpy(Y_train_forecast)
    train_forecast_dataset = TensorDataset(tensor_x_train, tensor_y_train)
    train_forecast_loader = DataLoader(train_forecast_dataset, batch_size=64, shuffle=True)
    
    tcn_model = TCNForecaster(
        lookback_history=lookback, 
        forecast_horizon=forecast_horizon,
        num_channels=config['module2']['tcn_channels']
    )
    
    tcn_trainer = Module2Trainer(tcn_model, lr=lr_tcn, device=device)
    tcn_save_path = os.path.join(models_dir, "tcn_forecaster.pth")
    tcn_trainer.fit(train_forecast_loader, epochs=epochs_tcn, save_path=tcn_save_path)
    
    # 8. Evaluate Module 1 (Anomaly Detection)
    print("\n--- Step 6: Evaluating Module 1 (Anomaly Detection) ---")
    N_test = test_raw.shape[0]
    
    # Align sliding window predictions to sequence indices (window L-1 predicts status of L-1 index)
    test_sequence_flags = np.zeros(N_test, dtype=np.int32)
    test_sequence_flags[window_size - 1:] = test_flags
    
    test_mask = loader.get_anomaly_mask(args.channel, N_test)
    
    # Compute classification metrics
    precision = precision_score(test_mask, test_sequence_flags, zero_division=0)
    recall = recall_score(test_mask, test_sequence_flags, zero_division=0)
    f1 = f1_score(test_mask, test_sequence_flags, zero_division=0)
    
    print(f"Total anomaly timesteps in ground truth: {np.sum(test_mask)}")
    print(f"Total anomaly timesteps flagged by model: {np.sum(test_sequence_flags)}")
    print(f"Point-wise Precision: {precision:.4f}")
    print(f"Point-wise Recall:    {recall:.4f}")
    print(f"Point-wise F1-score:  {f1:.4f}")
    
    # 9. Evaluate Module 2 (Forecasting Accuracy)
    print("\n--- Step 7: Evaluating Module 2 (Forecasting Accuracy) ---")
    tcn_model.eval()
    tensor_x_test = torch.from_numpy(X_test_forecast).to(device)
    with torch.no_grad():
        Y_test_pred = tcn_model(tensor_x_test).cpu().numpy()
        
    print(f"{"Horizon":<10} | {"MAE":<10} | {"RMSE":<10}")
    print("-"*36)
    
    # Compute error metrics for horizons 10, 50, 100
    for H_eval in [10, 50, 100]:
        y_true = Y_test_forecast[:, :H_eval]
        y_pred = Y_test_pred[:, :H_eval]
        
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        print(f"H={H_eval:<8} | {mae:.6f} | {rmse:.6f}")
        
    print("\n" + "="*60)
    print("ASTROSENTINEL PIPELINE TRAINING & EVALUATION COMPLETE!")
    print("="*60)

if __name__ == '__main__':
    main()
