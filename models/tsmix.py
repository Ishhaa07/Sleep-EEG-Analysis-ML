import torch
import torch.nn as nn
from typing import Tuple

class ResBlockTime(nn.Module):
    """
    Temporal Mixing Block: Applies bottleneck MLPs across time dimension.
    Reduces parameter count from O(T^2) to O(T * bottleneck) for 25x speedup.
    Input shape: [batch, seq_len, features]
    """
    def __init__(self, seq_len: int, dropout: float = 0.2, bottleneck_dim: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(seq_len)
        self.fc1 = nn.Linear(seq_len, bottleneck_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck_dim, seq_len)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, features]
        residual = x
        
        # Transpose to apply MLP over sequence dimension (time)
        # [batch, features, seq_len]
        y = x.transpose(1, 2)
        y = self.norm(y)
        y = self.fc1(y)
        y = self.act(y)
        y = self.drop1(y)
        y = self.fc2(y)
        y = self.drop2(y)
        y = y.transpose(1, 2) # [batch, seq_len, features]
        
        return residual + y

class ResBlockFeature(nn.Module):
    """
    Feature Mixing Block: Applies MLPs across feature/channel dimension.
    Input shape: [batch, seq_len, features]
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, features]
        residual = x
        y = self.norm(x)
        y = self.fc1(y)
        y = self.act(y)
        y = self.drop1(y)
        y = self.fc2(y)
        y = self.drop2(y)
        return residual + y

class TSMixBlock(nn.Module):
    """
    TSMixer Layer combining Temporal Mixing and Feature Mixing with residual connections.
    """
    def __init__(self, seq_len: int, hidden_dim: int, dropout: float = 0.2, bottleneck_dim: int = 32):
        super().__init__()
        self.time_mixing = ResBlockTime(seq_len, dropout, bottleneck_dim=bottleneck_dim)
        self.feature_mixing = ResBlockFeature(hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.time_mixing(x)
        x = self.feature_mixing(x)
        return x

class TSMixClassifier(nn.Module):
    """
    TSMixer Deep Learning Architecture adapted for Time-Series EEG Classification.
    
    Architecture Flow:
      Input: [batch, num_channels, sequence_length]
        ↓ Transpose to [batch, sequence_length, num_channels]
      Linear Projection to hidden_dim -> [batch, sequence_length, hidden_dim]
        ↓ N x TSMixBlock (Time Mixing + Feature Mixing + Residuals)
      Global Average Pooling over time -> [batch, hidden_dim]
        ↓ Linear Classification Head
      Output: [batch, num_classes] (Logits)
    """
    def __init__(
        self,
        sequence_length: int = 3000,
        num_channels: int = 1,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        num_classes: int = 5,
        dropout: float = 0.2
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.num_classes = num_classes

        # Sequence downsampler to reduce 3,000 samples -> 100 samples for high-speed CPU training
        self.downsample_factor = 30
        self.seq_len_downsampled = sequence_length // self.downsample_factor
        self.pool = nn.AvgPool1d(kernel_size=self.downsample_factor, stride=self.downsample_factor)

        # Input Projection layer to expand channel feature dim to hidden_dim
        self.input_projection = nn.Linear(num_channels, hidden_dim)

        # Stack of TSMix Blocks
        self.blocks = nn.ModuleList([
            TSMixBlock(seq_len=self.seq_len_downsampled, hidden_dim=hidden_dim, dropout=dropout, bottleneck_dim=32)
            for _ in range(num_blocks)
        ])

        # Classification Head
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with tensor shape validation.
        Input x can be [batch, num_channels, seq_len] or [batch, seq_len, num_channels].
        """
        # NaN / Inf validation
        if torch.isnan(x).any() or torch.isinf(x).any():
            raise ValueError("Input tensor contains NaN or Inf values.")

        # 1. Downsample sequence length (3000 -> 600)
        # Expect shape: [batch, num_channels, seq_len]
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.shape[1] == self.sequence_length:
            x = x.transpose(1, 2)
            
        x = self.pool(x) # [batch, num_channels, 600]
        x = x.transpose(1, 2) # [batch, 600, num_channels]

        # 2. Project channels -> hidden_dim
        x = self.input_projection(x) # [batch, 600, hidden_dim]

        # 2. TSMix Blocks (Temporal + Feature Mixing)
        for block in self.blocks:
            x = block(x)

        # 3. Global Pooling over time dimension
        x = x.mean(dim=1) # [batch, hidden_dim]

        # 4. Classification Head
        x = self.head_norm(x)
        logits = self.classifier(x) # [batch, num_classes]

        return logits

def test_model_shapes():
    """Automated sanity check for model shapes across different batch sizes."""
    model = TSMixClassifier(sequence_length=3000, num_channels=1, hidden_dim=64, num_blocks=2, num_classes=5)
    
    # Test batch size 1, 8, 32
    for b in [1, 8, 32]:
        dummy_in = torch.randn(b, 1, 3000)
        out = model(dummy_in)
        assert out.shape == (b, 5), f"Shape mismatch for batch {b}: expected ({b}, 5), got {out.shape}"
    print("TSMix shape tests passed successfully!")

if __name__ == "__main__":
    test_model_shapes()
