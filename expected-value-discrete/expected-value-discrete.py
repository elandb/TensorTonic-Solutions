import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    # Write code here
    ret = 0.0
    for value, poss in zip(x,p):
        ret += value * poss
    return ret
        