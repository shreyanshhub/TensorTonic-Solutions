import numpy as np

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    # Write code here

    g_ = np.asarray(g)
    G_ = np.asarray(G)
    w_ = np.asarray(w)

    G_t = np.square(g_) + G_ 

    w_t = w_ - lr*g_/np.sqrt(G_t+eps)

    return {"new_w":w_t,"new_G":G_t}
    
    
    pass