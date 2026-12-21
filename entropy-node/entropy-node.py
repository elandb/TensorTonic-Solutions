import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    if len(y) == 0:
        return 0
    h = 0.0
    uniq_y,counts = np.unique(y, return_counts=True)
    prob = counts / len(y)
    h += (-(prob * np.log2(prob)))
    return sum(h)
    