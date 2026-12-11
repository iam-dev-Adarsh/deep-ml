import numpy as np

def pad_to(a: np.ndarray, j: int) -> np.ndarray:
    """Pad a with zeros (or truncate) to length j."""
    # Your code here
    out_idx = np.arange(j)
    in_idx = np.arange(len(a))
    mask = ((out_idx[:, None] == in_idx[None,:]) & (out_idx[:, None] < len(a))).astype(np.float64)
    return mask @ a.astype(np.float64)
