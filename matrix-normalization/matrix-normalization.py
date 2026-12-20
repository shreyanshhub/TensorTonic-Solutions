import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    matrix_ = np.asarray(matrix)
    l2 = np.sqrt(np.sum(matrix_**2,axis=axis,keepdims=True))
    l1 = np.sum(np.abs(matrix_),axis=axis,keepdims=True)
    other = np.max(np.abs(matrix_),axis=axis,keepdims=True)
    if norm_type == "l2":
        return matrix_/np.where(l2>0,l2,1.0)
    elif norm_type == "l1":
        return matrix_/np.where(l1>0,l1,1.0)
    else:
        return matrix_/np.where(other>0,other,1.0)
    
    pass