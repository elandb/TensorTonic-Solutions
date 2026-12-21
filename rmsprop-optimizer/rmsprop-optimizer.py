import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:
    """
    Returns (new_w, new_s) with the same shapes as the inputs.
    """
    # Write code here
    w_array,g_array,s_array = np.asarray(w, dtype=np.float32), np.asarray(g,dtype=np.float32), np.asarray(s,dtype=np.float32)
    s_t = beta * s_array + (1-beta) * g_array * g_array
    w_t = w - lr / np.sqrt(s_t + eps) * g_array
    return (w_t.tolist(), s_t.tolist())