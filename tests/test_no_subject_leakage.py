import pytest
from utils.validation import validate_dataset
from training.dataset import verify_subject_split_no_leakage, prepare_subject_datasets

def test_subject_split_no_leakage():
    """
    Mandatory Subject Leakage Verification Test.
    Ensures train, val, and test subject sets are strictly disjoint.
    """
    train_subjs = ["SC400", "SC401", "SC402", "SC403"]
    val_subjs = ["SC404", "SC405"]
    test_subjs = ["SC406", "SC407"]

    # Valid split must pass
    assert verify_subject_split_no_leakage(train_subjs, val_subjs, test_subjs) is True

    # Leaking train and val must raise ValueError
    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        verify_subject_split_no_leakage(train_subjs + ["SC404"], val_subjs, test_subjs)

    # Leaking train and test must raise ValueError
    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        verify_subject_split_no_leakage(train_subjs + ["SC406"], val_subjs, test_subjs)

    # Leaking val and test must raise ValueError
    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        verify_subject_split_no_leakage(train_subjs, val_subjs + ["SC406"], test_subjs)
