import numpy as np

def bucketize(v: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """Return bucket indices for v given sorted boundaries."""
    # Your code here
    ge_mask = v[:,None] >= boundaries[None,:]
    return ge_mask.sum(axis = 1).astype(np.int64)
