import numpy as np

def adamw_step(w: list, m: list, v: list, grad: list, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, weight_decay: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w, new_m, and new_v.
    """
    # Write code here
    new_m = beta1 * np.asarray(m, dtype=float) + (1-beta1) * np.asarray(grad)
    new_v = beta2 * np.asarray(v, dtype=float) + (1-beta2) * np.pow(np.asarray(grad, dtype=float), 2)
    new_w = np.asarray(w, dtype=float) - lr * (new_m / (np.sqrt(new_v) + eps)) - lr * weight_decay * np.asarray(w, dtype=float)
    return {
        "new_m":new_m,
        "new_v":new_v,
        "new_w":new_w
    }
    