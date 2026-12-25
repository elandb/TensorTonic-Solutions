import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    # Write code here
    X = np.asarray(matrix, dtype=float)

    if norm_type == "l1":
        norms = np.sum(np.abs(X), axis=axis, keepdims=True)
    elif norm_type == "l2":
        norms = np.sqrt(np.sum(X * X, axis=axis, keepdims=True))
    elif norm_type == "max":
        norms = np.max(np.abs(X), axis=axis, keepdims=True)
    else:
        raise ValueError(f"Invalid norm type: {norm_type}")

    # Keep zero slices unchanged instead of dividing by zero.
    safe_norms = np.where(norms == 0, 1.0, norms)
    return X / safe_norms