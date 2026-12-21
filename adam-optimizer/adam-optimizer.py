import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    # Write code here
    param_new = []
    m_new = []
    v_new = []
    for i in range(len(param)):
        m_i = beta1 * m[i] + (1-beta1) * grad[i]
        v_i = beta2 * v[i] + (1-beta2) * grad[i] * grad[i]
        m_new.append(m_i)
        v_new.append(v_i)
        m_hat_i = m_i / (1-np.pow(beta1, t))
        v_hat_i = v_i / (1-np.pow(beta2, t))
        param_new.append(param[i] - lr * m_hat_i / (np.sqrt(v_hat_i) + eps) )

    return (np.asarray(param_new), np.asarray(m_new), np.asarray(v_new))
    