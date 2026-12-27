import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    # Write code here
    p = np.asarray(p)
    q = np.asarray(q)

    return float(np.sum(p*np.log(np.where(p>0,p,1)/(np.where(q>eps,q,eps))))) 
    pass