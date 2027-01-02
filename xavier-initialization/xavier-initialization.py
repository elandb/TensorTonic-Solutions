import math

def xavier_initialization(W: list, fan_in: int, fan_out: int) -> list:
    """
    Returns the weights mapped to the Xavier uniform range.
    """
    # Write code here
    limit = math.sqrt( 6 / (fan_in + fan_out))
    for row_idx, row_value in enumerate(W):
        for col_idx, col_value in enumerate(row_value):
            W[row_idx][col_idx] =  W[row_idx][col_idx] * 2 * limit - limit
    return W