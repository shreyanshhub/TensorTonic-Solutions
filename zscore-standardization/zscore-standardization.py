import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # Write code here
    Y = np.array(X)
    mu = np.mean(Y,axis=axis,keepdims=True)
    sigma = np.std(Y,axis=axis,keepdims=True)

    z = (Y-mu)/np.where(sigma>eps,sigma,1.0)

    return z
    pass