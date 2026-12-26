import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    # Write code here
    X = np.asarray(x, dtype=float)
    mean = np.mean(X)
    std = np.std(X, ddof=1)
    t = (mean - mu0) / ( std / np.sqrt(len(x)))
    return t

    