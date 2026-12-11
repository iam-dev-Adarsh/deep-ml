import numpy as np

def eye(n: int) -> np.ndarray:
    """n x n identity matrix without np.eye."""
    # Your code here
    idx = np.arange(n)
    return idx[None,:] == idx[:, None]
