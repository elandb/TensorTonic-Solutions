import numpy as np

def nesterov_momentum_step(w: list, v: list, grad: list, lr: float = 0.01, momentum: float = 0.9) -> dict:
    """
    Returns a dictionary with new_w and new_v.
    """
    # Write code here
    new_v = np.asarray(v, dtype=float) * momentum + lr  * np.asarray(grad, dtype=float)
    new_w = np.asarray(w, dtype=float) - new_v
    return {
        "new_w": new_w,
        "new_v": new_v
    }
    