import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    # Write code here
    values = np.asarray(v)
    return np.sqrt(np.sum(values**2,axis=-1))
    pass