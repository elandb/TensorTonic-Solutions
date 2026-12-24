import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dot =  a @ b
    a_l2 = np.linalg.norm(a)
    b_l2 = np.linalg.norm(b)

    if a_l2 * b_l2 == 0:
        return 0.0
    return dot / (a_l2*b_l2)