import numpy as np


def bucketize(v: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
  """Return bucket indices for v given sorted boundaries."""
  # Constraint: Do NOT call np.digitize, np.searchsorted, or torch.bucketize.
  # Must match torch.bucketize(v, boundaries, right=False) for ascending sorted boundaries:
  #   - out[i] = 0 if v[i] < boundaries[0]
  #   - out[i] = k if boundaries[k-1] <= v[i] < boundaries[k]
  #   - out[i] = len(boundaries) if v[i] >= boundaries[-1]
  # Key insight: Since boundaries is sorted ascending, each boundary b_k that satisfies v[i] >= b_k
  # increments the bucket index by 1. Counting how many boundaries v[i] is >= to gives the exact bucket index.
  # Broadcasting + count mechanics:
  #   1. Reshape v to column (len(v), 1) and boundaries to row (1, len(boundaries)).
  #   2. Evaluate (v[:, None] >= boundaries[None, :]) to produce a (len(v), len(boundaries)) boolean matrix
  #      where entry [i, k] is True iff v[i] >= boundaries[k].
  #   3. Sum across axis=1 (and cast to integer dtype, e.g., np.int64) so each row i gets the count of
  #      boundaries that v[i] is greater than or equal to (0 if below all boundaries, up to len(boundaries) if >= all).
  ge_mask = v[:, None] >= boundaries[None, :]
  return ge_mask.sum(axis=1).astype(np.int64)