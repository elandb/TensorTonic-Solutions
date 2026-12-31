import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    i = np.arange(len(y_true))
    y_pred = np.asarray(y_pred,dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    c = y_pred[i, y_true]
    return -np.mean(np.log(c))
    
    