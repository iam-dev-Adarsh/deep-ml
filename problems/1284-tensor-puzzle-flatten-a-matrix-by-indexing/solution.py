import numpy as np

def flatten(A: np.ndarray) -> np.ndarray:
    """Row-major flatten of 2-D array A without reshape/ravel."""
    # Your code here
    nrows , ncols = A.shape
    k = np.arange(nrows*ncols)
    rows = k // ncols
    cols = k % ncols
    return A[rows,cols]
