import numpy as np


def true_distances(mask):
  """Distance to the previous and next True along the last axis, -1 where none exists."""
  # Constraint: Do NOT loop over elements in Python; use vectorized NumPy operations such as cumulative maxima.
  # Input & Output spec:
  #   - Accept a 1-D or 2-D boolean array (or list convertible to boolean array); 2-D arrays are processed row by row along the last axis (-1).
  #   - For position i in a row:
  #       prev[i] = i - j where j is the largest index <= i with mask[..., j] == True, or -1 if none exists.
  #       next[i] = j - i where j is the smallest index >= i with mask[..., j] == True, or -1 if none exists.
  #     At a True position (i == j), both prev[i] and next[i] are 0.
  #   - Return {"prev": ..., "next": ...} containing nested Python lists of ints with the exact same shape as mask.
  #     An empty 1-D array returns {"prev": [], "next": []}.
  # Vectorized last-axis propagation mechanics:
  #   1. Convert input to a boolean array arr and extract n = arr.shape[-1] along the last axis.
  #      If n == 0, return empty lists preserving leading dimensions (e.g., [] for 1-D, [[] for _ in range(rows)] for 2-D).
  #   2. Construct index row idx = np.arange(n, dtype=np.int64) reshaped to broadcast cleanly across arr's leading dimensions.
  #   3. Previous True index along axis=-1:
  #      Place idx where arr is True and -1 where False, then apply np.maximum.accumulate(..., axis=-1) so each position
  #      gets the largest index <= i where arr is True (or -1 if none precedes it).
  #      Where last_prev >= 0, prev_dist = idx - last_prev; otherwise -1.
  #   4. Next True index along axis=-1:
  #      Reverse along the last axis (arr[..., ::-1]), place mirrored index (n - 1) - idx (or equivalently idx along reversed axis),
  #      use np.maximum.accumulate(..., axis=-1) on the reversed axis to find the nearest True at or after i,
  #      flip back along axis=-1, and compute next_dist = first_next - idx where first_next >= 0 (else -1).
  #   5. Convert prev_dist and next_dist to Python lists of ints via .astype(int).tolist().
  arr = np.asarray(mask, dtype=bool)
  n = arr.shape[-1]

  if n == 0:
    empty = np.empty(arr.shape, dtype=int).tolist()
    return {"prev": empty, "next": empty}

  # Shape (1, n) for 2-D or (n,) for 1-D broadcasts cleanly along the last axis
  idx = np.arange(n, dtype=np.int64)
  if arr.ndim == 2:
    idx_b = idx[None, :]
  else:
    idx_b = idx

  # Forward pass: largest index j <= i where arr is True (-1 if none)
  prev_anchors = np.where(arr, idx_b, -1)
  last_prev = np.maximum.accumulate(prev_anchors, axis=-1)
  prev_dist = np.where(last_prev >= 0, idx_b - last_prev, -1)

  # Backward pass via reversing the last axis: smallest index j >= i where arr is True
  rev_arr = arr[..., ::-1]
  rev_anchors = np.where(rev_arr, idx_b, -1)
  rev_last_prev = np.maximum.accumulate(rev_anchors, axis=-1)[..., ::-1]
  # Convert reversed-axis coordinate back to original column index: (n - 1) - rev_idx
  first_next = np.where(rev_last_prev >= 0, (n - 1) - rev_last_prev, -1)
  next_dist = np.where(first_next >= 0, first_next - idx_b, -1)

  return {
      "prev": prev_dist.astype(int).tolist(),
      "next": next_dist.astype(int).tolist(),
  }