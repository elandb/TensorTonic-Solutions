import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pe = np.zeros((seq_len,d_model),dtype=np.float32)
    pos = np.arange(seq_len)[:, np.newaxis]
    two_i = np.arange(0, d_model, 2)
    div_term = np.exp(two_i * (-np.log(base) / d_model))
    angles = pos * div_term
    pe[:, 0::2] = np.sin(angles)
    
    n_odd = d_model // 2
    pe[:, 1::2] = np.cos(angles[:, :n_odd])
    return pe