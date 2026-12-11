import numpy as np

def repeat_rows(a: np.ndarray, d: int) -> np.ndarray:
    """Stack d copies of 1-D array a as rows."""
    # Your code here
    ones_col = np.ones((d,1), dtype = a.dtype)
    return ones_col * a[None, :]
