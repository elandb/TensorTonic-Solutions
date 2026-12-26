import numpy as np


def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    M = np.asarray(A, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        return None

    n = M.shape[0]
    # [A | I]
    aug = np.hstack([M, np.eye(n)])

    for col in range(n):
        # Partial pivoting: pick the largest |value| in this column
        pivot_row = col + np.argmax(np.abs(aug[col:, col]))
        if np.isclose(aug[pivot_row, col], 0.0):
            return None  # singular matrix

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        # Scale pivot row so the diagonal entry becomes 1
        aug[col] = aug[col] / aug[col, col]

        # Eliminate the rest of this column
        for row in range(n):
            if row == col:
                continue
            aug[row] = aug[row] - aug[row, col] * aug[col]

    return aug[:, n:]