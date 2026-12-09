import torch
import torch.nn as nn

class LSTMBaselineClassifier(nn.Module):
    """
    Bidirectional LSTM Baseline Model for Sleep Stage Classification.
    Provides performance baseline against TSMix.
    """
    def __init__(
        self,
        sequence_length: int = 3000,
        num_channels: int = 1,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.2,
        bidirectional: bool = True
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.downsample_factor = 30
        self.pool = nn.AvgPool1d(kernel_size=self.downsample_factor, stride=self.downsample_factor)

        self.lstm = nn.LSTM(
            input_size=num_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )

        self.fc = nn.Linear(hidden_dim * self.num_directions, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input x: [batch, num_channels, sequence_length] or [batch, sequence_length, num_channels]
        """
        if x.ndim == 2:
            x = x.unsqueeze(0)
            
        if x.shape[1] == self.sequence_length:
            x = x.transpose(1, 2)

        x = self.pool(x) # [batch, num_channels, 100]
        x = x.transpose(1, 2) # [batch, 100, num_channels]

        # lstm_out: [batch, seq_len, hidden_dim * num_directions]
        lstm_out, (hn, cn) = self.lstm(x)

        # Global average pooling over time
        pooled = lstm_out.mean(dim=1)

        # Linear classification
        logits = self.fc(pooled)
        return logits

def test_lstm_shapes():
    model = LSTMBaselineClassifier(sequence_length=3000, num_channels=1, hidden_dim=64, num_layers=2, num_classes=5)
    for b in [1, 8, 32]:
        dummy = torch.randn(b, 1, 3000)
        out = model(dummy)
        assert out.shape == (b, 5), f"LSTM shape mismatch for batch {b}: {out.shape}"
    print("LSTM baseline shape tests passed!")

if __name__ == "__main__":
    test_lstm_shapes()
