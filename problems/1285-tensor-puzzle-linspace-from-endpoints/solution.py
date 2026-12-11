import numpy as np

def linspace(start, stop, n: int) -> np.ndarray:
    """n evenly spaced values from start to stop inclusive."""
    # Your code here
    start_val = np.asarray(start, dtype = np.float64)
    stop_val = np.asarray(stop, dtype = np.float64)

    if n <= 0:
        return np.empty(0, dtype = np.float64)
    if n == 1 :
        return np.array([float(start_val)] , dtype =np.float64)

    t = np.arange(n , dtype = np.float64) / (n-1)
    return start_val + t * (stop_val - start_val)        