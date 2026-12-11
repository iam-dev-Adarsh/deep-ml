import numpy as np

def sequence_mask(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Zero out positions j >= lengths[i] in each row i."""
    # Your code here
    _ , seq = values.shape
    positions = np.arange(seq)[None,:]
    col_lengths = lengths[:,None]
    mask = (positions < col_lengths).astype(values.dtype)
    return values * mask
