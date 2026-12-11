import numpy as np

def scatter_add(values: np.ndarray, indices: np.ndarray, n_bins: int) -> np.ndarray:
    """Sum values into bins given by indices."""
    # Your code here
    bins = np.arange(n_bins)[:,None]
    mask = (bins == indices[None,:]).astype(values.dtype)
    return mask@values 
