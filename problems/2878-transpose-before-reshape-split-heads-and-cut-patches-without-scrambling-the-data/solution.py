import numpy as np


def split_heads(x: np.ndarray, num_heads: int) -> np.ndarray:
  """(B, S, D) -> (B, num_heads, S, D / num_heads); head h
  owns feature block h of every position."""
  # Constraint: Preserve input dtype; raise ValueError if x is not 3-D or D is not divisible by num_heads (or num_heads <= 0).
  # Mechanics:
  #   1. Validate ndim == 3, num_heads > 0, and D % num_heads == 0, then compute d = D // num_heads.
  #   2. Reshape (B, S, D) -> (B, S, num_heads, d) so head index is exposed as its own axis.
  #   3. Transpose axes (0, 2, 1, 3) -> (B, num_heads, S, d) so head is before sequence position.
  arr = np.asarray(x)
  if arr.ndim != 3:
    raise ValueError("x must be 3-dimensional")
  if num_heads <= 0 or arr.shape[2] % num_heads != 0:
    raise ValueError("D must be divisible by num_heads")

  B, S, D = arr.shape
  d = D // num_heads
  reshaped = arr.reshape(B, S, num_heads, d)
  return np.transpose(reshaped, (0, 2, 1, 3))


def merge_heads(y: np.ndarray) -> np.ndarray:
  """(B, H, S, d) -> (B, S, H * d): the inverse of
  split_heads."""
  # Constraint: Preserve input dtype; raise ValueError if y is not 4-D.
  # Mechanics:
  #   1. Validate ndim == 4 and unpack (B, H, S, d).
  #   2. Transpose axes (0, 2, 1, 3) -> (B, S, H, d) to put H and d adjacent in order.
  #   3. Reshape (B, S, H, d) -> (B, S, H * d) to merge H and d back into the feature axis.
  arr = np.asarray(y)
  if arr.ndim != 4:
    raise ValueError("y must be 4-dimensional")

  B, H, S, d = arr.shape
  transposed = np.transpose(arr, (0, 2, 1, 3))
  return transposed.reshape(B, S, H * d)


def patchify(images: np.ndarray, patch: int) -> np.ndarray:
  """(B, H, W, C) -> (B, (H/p)*(W/p), p*p*C): patches row
  by row, each flattened as (row, column, channel)."""
  # Constraint: Preserve input dtype; raise ValueError if images is not 4-D or H or W is not divisible by patch (or patch <= 0).
  # Mechanics:
  #   1. Validate ndim == 4, patch > 0, H % patch == 0, and W % patch == 0.
  #   2. Split H -> (gh, p) and W -> (gw, p): shape (B, gh, p, gw, p, C) where gh = H // p, gw = W // p.
  #   3. Transpose axes (0, 1, 3, 2, 4, 5) -> (B, gh, gw, p, p, C) so patch grid (gh, gw) comes first,
  #      followed by intra-patch (p, p, C) in row-major order.
  #   4. Reshape to (B, gh * gw, p * p * C).
  arr = np.asarray(images)
  if arr.ndim != 4:
    raise ValueError("images must be 4-dimensional")
  if patch <= 0 or arr.shape[1] % patch != 0 or arr.shape[2] % patch != 0:
    raise ValueError("H and W must be divisible by patch")

  B, H, W, C = arr.shape
  gh = H // patch
  gw = W // patch
  split = arr.reshape(B, gh, patch, gw, patch, C)
  grouped = np.transpose(split, (0, 1, 3, 2, 4, 5))
  return grouped.reshape(B, gh * gw, patch * patch * C)


def unpatchify(
    patches: np.ndarray, patch: int, height: int, width: int
) -> np.ndarray:
  """(B, N, p*p*C) -> (B, height, width, C): the inverse of
  patchify."""
  # Constraint: Preserve input dtype; raise ValueError if patches is not 3-D, height or width is not divisible by patch,
  # N != (height // patch) * (width // patch), or last axis is not divisible by patch * patch (or patch <= 0).
  # Mechanics:
  #   1. Validate ndim == 3, patch > 0, height % patch == 0, width % patch == 0.
  #   2. Compute gh = height // patch, gw = width // patch; check N == gh * gw and patches.shape[2] % (patch * patch) == 0.
  #   3. Compute C = patches.shape[2] // (patch * patch) and reshape (B, gh * gw, patch * patch * C) -> (B, gh, gw, patch, patch, C).
  #   4. Transpose axes (0, 1, 3, 2, 4, 5) -> (B, gh, patch, gw, patch, C) (inverse permutation of patchify).
  #   5. Reshape to (B, height, width, C).
  arr = np.asarray(patches)
  if arr.ndim != 3:
    raise ValueError("patches must be 3-dimensional")
  if patch <= 0 or height % patch != 0 or width % patch != 0:
    raise ValueError("height and width must be divisible by patch")

  gh = height // patch
  gw = width // patch
  expected_n = gh * gw
  patch_area = patch * patch

  B, N, flat_dim = arr.shape
  if N != expected_n:
    raise ValueError(
        "N must equal (height // patch) * (width // patch)"
    )
  if flat_dim % patch_area != 0:
    raise ValueError("last axis must be divisible by patch * patch")

  C = flat_dim // patch_area
  unpacked = arr.reshape(B, gh, gw, patch, patch, C)
  grid = np.transpose(unpacked, (0, 1, 3, 2, 4, 5))
  return grid.reshape(B, height, width, C)