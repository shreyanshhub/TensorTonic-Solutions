import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # Write code here
    g = np.asarray(g)

    norm = np.linalg.norm(g)

    return np.where(norm<=max_norm,g,g*max_norm/norm)
    pass