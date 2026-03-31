import torch
import torch.nn as nn


class MelFramePredictor(nn.Module):
    """Predicts next Mel frame sequence from previous frames."""

    def __init__(self, n_mels=64, hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_mels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_mels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: [batch, seq_len, n_mels]
        y, _ = self.lstm(x)
        return self.head(y)
