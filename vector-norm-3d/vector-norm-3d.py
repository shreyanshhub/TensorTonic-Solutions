import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    # Write code here
    val = np.asarray(v)

    return np.sqrt(np.sum(val**2,axis=-1))
    pass