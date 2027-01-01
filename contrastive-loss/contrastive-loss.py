import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    a = np.asarray(a,dtype=float)
    b = np.asarray(b,dtype=float)
    y = np.asarray(y,dtype=float)

    diff = np.atleast_2d(a-b)

    norm = np.linalg.norm(diff,axis=1)

    y_d = y*np.square(norm)

    nex = (1-y)*np.square(np.maximum(0,margin-norm))
    loss = (y_d+nex).mean() if reduction == "mean" else (y_d+nex).sum()

    return loss
    
    
    