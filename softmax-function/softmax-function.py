import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    l = np.asarray(x, dtype=float)
    m = np.max(l, axis=-1, keepdims=True)
    exp_values = np.exp(l - m)
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)