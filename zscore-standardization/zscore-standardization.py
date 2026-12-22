import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # Write code here
    A = np.asarray(X)
    mean = np.mean(A, axis=axis, keepdims=True)
    std = np.std(X, axis=axis, keepdims=True)
    safe_std = np.where(std > eps, std, 1.0)
    return (A-mean) / safe_std