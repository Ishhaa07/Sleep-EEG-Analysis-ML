import numpy as np
import pytest
from preprocessing.normalization import z_score_normalize
from preprocessing.artifact_removal import detect_epoch_artifacts, filter_clean_epochs

def test_z_score_normalize():
    data = np.random.randn(10, 1, 3000) * 50.0 + 10.0
    norm_data, params = z_score_normalize(data)
    
    assert norm_data.shape == data.shape
    assert np.allclose(np.mean(norm_data, axis=(0, 2)), 0.0, atol=1e-5)
    assert np.allclose(np.std(norm_data, axis=(0, 2)), 1.0, atol=1e-2)

def test_artifact_detection():
    # Clean epoch
    clean_epoch = np.random.randn(1, 3000) * 10.0
    assert detect_epoch_artifacts(clean_epoch, max_amplitude_uv=500.0) is True

    # Extreme spike artifact (> 500 uV)
    spike_epoch = clean_epoch.copy()
    spike_epoch[0, 500] = 1000.0
    assert detect_epoch_artifacts(spike_epoch, max_amplitude_uv=500.0) is False

    # Flatline artifact
    flat_epoch = np.zeros((1, 3000))
    assert detect_epoch_artifacts(flat_epoch, min_std_uv=0.2) is False

def test_filter_clean_epochs():
    epochs = np.random.randn(5, 1, 3000) * 10.0
    epochs[1, 0, 100] = 2000.0 # Spike in epoch 1
    labels = np.array([0, 1, 2, 3, 4])

    clean_ep, clean_lb, stats = filter_clean_epochs(epochs, labels, max_amplitude_uv=500.0)
    assert len(clean_ep) == 4
    assert stats["rejected_epochs"] == 1
