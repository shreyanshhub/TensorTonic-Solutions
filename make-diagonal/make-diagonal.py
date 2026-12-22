import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, N).
    """
    # Write code here

    v = np.asarray(v)

    x = np.zeros((len(v),len(v)))
    for i in range(len(x)):
        for j in range(len(x)):
            if i == j:
                x[i,j] = v[i]

    return x
    pass