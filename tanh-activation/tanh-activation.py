import numpy as np

def tanh(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    v = np.asarray(x, dtype=float)
    return (np.exp(v) - np.exp(v * -1)) / (np.exp(v) + np.exp(v * -1))