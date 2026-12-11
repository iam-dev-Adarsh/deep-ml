import numpy as np

def heaviside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise heaviside with zero-value b."""
    # Your code here
    out_dtype = np.result_type(a.dtype,b.dtype, np.float64)
    is_zero = (a == 0).astype(out_dtype)
    is_pos = (a>0).astype(out_dtype)
    return is_pos  + is_zero * b.astype(out_dtype) 
