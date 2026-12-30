import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here

    Z1 = np.asarray(Z1)
    Z2 = np.asarray(Z2)

    S = Z1@Z2.T/temperature

    S = S - np.max(S,axis=1,keepdims=True)

    log_probs = S - np.log(np.sum(np.exp(S),axis=1,keepdims=True))

    return -np.mean(np.diag(log_probs))


    
