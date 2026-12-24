from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    mean = np.mean(x)
    median = np.median(x)
    vals, counts = np.unique(x, return_counts=True)
    mode_val = vals[np.argmax(counts)]
    return {
        'mean': mean,
        'median': median,
        'mode': mode_val
    }