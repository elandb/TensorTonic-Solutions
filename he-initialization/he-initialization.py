import math

def he_initialization(W: list, fan_in: int) -> list:
    """
    Returns the weights mapped to the He uniform range.
    """
    # Write code here
    limit = math.sqrt(6 / fan_in)
    w = [ [ x * 2 * limit - limit  for x in row ] for row in W ]
    return w