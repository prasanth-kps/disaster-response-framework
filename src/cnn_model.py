"""
CNN-based feature extraction for the Fault-Tolerant Real-Time Resource Allocation Framework.

The CNN treats each row of tabular disaster data as a 1-D signal and learns
hierarchical spatial patterns across feature dimensions — early layers capture
basic patterns (e.g., severity gradients), middle layers capture structural
relationships (e.g., severity × proximity), and final layers identify high-level
disaster signatures used by the TabNet regressor.

Author: Penchala Siva Prasanth Kasa
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class DisasterCNN(nn.Module):
    """
    1-D Convolutional Neural Network for feature extraction from tabular disaster data.

    Architecture mirrors the paper's CNN description:
      Conv → ReLU → MaxPool → Conv → ReLU → MaxPool → Flatten → FC → Dropout → Output
    """

    def __init__(self, input_dim: int, output_dim: int = 64):
        super().__init__()
        self.input_dim  = input_dim
        self.output_dim = output_dim

        # Pad input_dim to next multiple of 4 for clean pooling
        self._padded = input_dim + (4 - input_dim % 4) % 4

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32,
                               kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64,
                               kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        flat_size = 64 * (self._padded // 4)
        self.fc1      = nn.Linear(flat_size, 128)
        self.dropout  = nn.Dropout(p=0.3)
        self.fc_out   = nn.Linear(128, output_dim)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-pad feature dimension to self._padded."""
        if self.input_dim == self._padded:
            return x
        pad_size = self._padded - self.input_dim
        return torch.nn.functional.pad(x, (0, pad_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, input_dim)  — normalised tabular features
        returns : (batch, output_dim) — extracted feature vector
        """
        x = self._pad(x)                       # (B, padded)
        x = x.unsqueeze(1)                     # (B, 1, padded)

        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))   # (B, 32, padded/2)
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))   # (B, 64, padded/4)

        x = x.view(x.size(0), -1)             # flatten
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc_out(x)                  # (B, output_dim)


class CNNSeverityPredictor(nn.Module):
    """
    End-to-end CNN that predicts disaster severity directly from tabular features.
    Used for standalone evaluation before the TabNet integration stage.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.backbone = DisasterCNN(input_dim, output_dim=64)
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features).squeeze(-1)


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    epochs:  int = 40,
    lr:      float = 1e-3,
    batch:   int = 64,
    device:  str | None = None,
) -> tuple[CNNSeverityPredictor, list[float], list[float]]:
    """
    Train the CNN severity predictor.

    Returns the trained model, training losses, and validation losses.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    input_dim = X_train.shape[1]
    model = CNNSeverityPredictor(input_dim).to(device)
    optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    criterion = nn.MSELoss()

    X_tr = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_tr = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_vl = torch.tensor(X_val,   dtype=torch.float32).to(device)
    y_vl = torch.tensor(y_val,   dtype=torch.float32).to(device)

    dataset  = TensorDataset(X_tr, y_tr)
    loader   = DataLoader(dataset, batch_size=batch, shuffle=True)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimiser.zero_grad()
            pred  = model(xb)
            loss  = criterion(pred, yb)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * xb.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_vl)
            val_loss = criterion(val_pred, y_vl).item()

        train_losses.append(epoch_loss / len(dataset))
        val_losses.append(val_loss)

    return model, train_losses, val_losses


def extract_cnn_features(
    model: DisasterCNN | CNNSeverityPredictor,
    X: np.ndarray,
    device: str | None = None,
) -> np.ndarray:
    """
    Extract the intermediate CNN feature representation for all rows in X.
    These features are concatenated with the original features and fed to TabNet.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    backbone = model.backbone if isinstance(model, CNNSeverityPredictor) else model
    backbone.eval().to(device)

    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        feats = backbone(X_t).cpu().numpy()
    return feats


def evaluate_cnn(
    model: CNNSeverityPredictor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str | None = None,
) -> dict:
    """Return MAE, RMSE, and per-sample predictions for the CNN model."""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.eval().to(device)
    X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        preds = model(X_t).cpu().numpy()

    mae  = float(np.mean(np.abs(preds - y_test)))
    rmse = float(np.sqrt(np.mean((preds - y_test) ** 2)))
    return {'mae': mae, 'rmse': rmse, 'predictions': preds, 'actuals': y_test}
