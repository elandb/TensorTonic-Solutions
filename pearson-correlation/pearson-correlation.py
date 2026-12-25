import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    X  = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(Xc*Xc, axis=0, keepdims=True))
    Z = Xc / norms

    R_manual = Z.T @ Z
    return R_manual
