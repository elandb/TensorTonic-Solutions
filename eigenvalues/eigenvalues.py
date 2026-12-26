import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    eigvals = np.linalg.eigvals(np.asarray(matrix,dtype=float))
    return np.sort(eigvals).real