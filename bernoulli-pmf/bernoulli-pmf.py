import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    # Write code here
    pmf = np.asarray(x, dtype=float)
    pmf = np.where(pmf, p, 1-p)
    return {
        'pmf': pmf,
        'mean': p,
        'variance': p* (1-p)
    }