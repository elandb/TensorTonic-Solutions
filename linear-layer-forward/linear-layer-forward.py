def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here

    def inner_dots(row:list, col: list) -> float:
        dots = 0.0
        for r,c in zip(row, col):
            dots += r * c 
        return dots

    def transpose(T: list):
        rows, cols = len(T), len(T[0])
        new_T = [[0] * rows for _ in range(cols)]
        for row_idx, row in enumerate(T):
            for col_idx,_ in enumerate(row):
                new_T[col_idx][row_idx] = T[row_idx][col_idx]
        return new_T   

    Y = [[0.0] * len(W[0]) for _ in range(len(X))]
    WT = transpose(W)

    for xidx, xrow in enumerate(X):
        for yidx, yrow in enumerate(WT):
            dots = inner_dots(xrow, yrow)
            dots += b[yidx]
            Y[xidx][yidx] = dots
    return Y
    