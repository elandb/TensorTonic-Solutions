import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    n = x.size
    rng = np.random.default_rng(seed)

    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = x[indices].mean(axis=1)

    alpha = 1.0 - ci
    lower, upper = np.quantile(boot_means, [alpha / 2, 1.0 - alpha / 2])
    return {
        'bootstrap_mean': float(boot_means.mean()),
        'lower': float(lower),
        'upper': float(upper)
    }