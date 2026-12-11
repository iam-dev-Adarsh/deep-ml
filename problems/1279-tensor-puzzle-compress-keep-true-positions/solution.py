import numpy as np


def compress(g: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Pack v[g] into the front of a zero vector of length len(v)."""
  # Constraint: Do NOT use np.compress, boolean fancy indexing v[g], or Python loops.
  # Must return a new array of the exact same length and dtype as v, zero-padded at the end.
  n = len(v)

  # 1. Assign each True entry its packed target destination index (0, 1, 2, ...).
  #    Example: g = [True, False, True, False]
  #    g.astype(int) -> [1, 0, 1, 0]
  #    prefix sum via lower-triangular matrix multiplication:
  #    L @ g_int     -> [1, 1, 2, 2]
  #    subtract 1    -> [0, 0, 1, 1]  (True entries at i=0 and i=2 get target indices 0 and 1)
  idx = np.arange(n)
  L = (idx[:, None] >= idx[None, :]).astype(int)
  target_pos = (L @ g.astype(int)) - 1

  # 2. Build an (n, n) routing/permutation matrix M where M[k, i] = 1 iff:
  #    - element i is selected (g[i] is True), AND
  #    - element i belongs at output slot k (target_pos[i] == k).
  #    Row k corresponds to output index k; Column i corresponds to input index i.
  #    For rows k >= number of True entries, no column matches -> row stays all zeros.
  M = ((idx[:, None] == target_pos[None, :]) & g[None, :]).astype(v.dtype)

  # 3. Matrix-vector product routes selected v[i] into leading slots and leaves trailing slots 0.
  return M @ v