import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    orig_label = np.asarray(y_true)
    orig_value = np.asarray(y_score)
    losses = np.maximum(0, margin - orig_label*orig_value)
    if reduction == "mean":
        return np.mean(losses)
    return np.sum(losses)
    
    