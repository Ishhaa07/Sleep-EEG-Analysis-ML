import torch
import pytest
from models.tsmix import TSMixClassifier
from models.lstm import LSTMBaselineClassifier

def test_tsmix_forward_pass():
    model = TSMixClassifier(sequence_length=3000, num_channels=1, hidden_dim=32, num_blocks=2, num_classes=5)
    
    # Test batch size 1, 4
    for b in [1, 4]:
        x = torch.randn(b, 1, 3000)
        out = model(x)
        assert out.shape == (b, 5)

def test_tsmix_nan_input_handling():
    model = TSMixClassifier(sequence_length=3000, num_channels=1, hidden_dim=32, num_blocks=2, num_classes=5)
    x = torch.randn(2, 1, 3000)
    x[0, 0, 100] = float('nan')
    
    with pytest.raises(ValueError, match="NaN or Inf"):
        model(x)

def test_lstm_forward_pass():
    model = LSTMBaselineClassifier(sequence_length=3000, num_channels=1, hidden_dim=32, num_layers=1, num_classes=5)
    x = torch.randn(2, 1, 3000)
    out = model(x)
    assert out.shape == (2, 5)
