from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class _SequenceLSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMForecaster:
    """PyTorch LSTM sequence forecaster wrapped with a tabular fit/predict interface."""

    def __init__(
        self,
        seq_len: int = 12,
        hidden_dim: int = 48,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.x_scaler = StandardScaler()
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.input_dim: int = 0
        self.state_dict_cpu: dict | None = None

    def _make_sequences(self, x_scaled: np.ndarray) -> np.ndarray:
        n = len(x_scaled)
        seqs = np.empty((n, self.seq_len, x_scaled.shape[1]), dtype=np.float32)
        for i in range(n):
            start = i - self.seq_len + 1
            if start >= 0:
                seqs[i] = x_scaled[start : i + 1]
            else:
                pad_count = -start
                pad = np.repeat(x_scaled[0:1], pad_count, axis=0)
                seqs[i] = np.vstack([pad, x_scaled[0 : i + 1]])
        return seqs

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LSTMForecaster":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        x_arr = X.to_numpy(dtype=np.float32)
        y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=np.float32)

        x_scaled = self.x_scaler.fit_transform(x_arr).astype(np.float32)
        self.y_mean = float(np.mean(y_arr))
        self.y_std = float(np.std(y_arr)) or 1.0
        y_scaled = ((y_arr - self.y_mean) / self.y_std).astype(np.float32)

        seqs = self._make_sequences(x_scaled)
        self.input_dim = x_scaled.shape[1]

        dataset = TensorDataset(torch.from_numpy(seqs), torch.from_numpy(y_scaled))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        net = _SequenceLSTMNet(input_dim=self.input_dim, hidden_dim=self.hidden_dim)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()

        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

        self.state_dict_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.state_dict_cpu is None:
            raise RuntimeError("LSTMForecaster must be fit before calling predict.")

        x_arr = X.to_numpy(dtype=np.float32)
        x_scaled = self.x_scaler.transform(x_arr).astype(np.float32)
        seqs = self._make_sequences(x_scaled)

        net = _SequenceLSTMNet(input_dim=self.input_dim, hidden_dim=self.hidden_dim)
        net.load_state_dict(self.state_dict_cpu)
        net.eval()

        with torch.no_grad():
            preds_scaled = net(torch.from_numpy(seqs)).cpu().numpy()
        return preds_scaled * self.y_std + self.y_mean
