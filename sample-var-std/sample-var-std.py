import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    data = np.asarray(x)
    ret = {}
    
    ret["variance"] = 1 / (len(x) - 1) * sum(np.pow(( data - np.mean(data)), 2))
    ret["standard_deviation"] = np.sqrt(ret["variance"] )
    return ret