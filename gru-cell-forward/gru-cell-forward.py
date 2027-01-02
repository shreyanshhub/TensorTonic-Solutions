import numpy as np

def gru_cell_forward(x: list, h_prev: list, params: dict) -> np.ndarray:
    """
    Returns the updated hidden state as a NumPy array matching the shape of h_prev.
    """
    # Write code here

    x = np.asarray(x)
    h_prev = np.asarray(h_prev)
    Wz = np.asarray(params["Wz"])
    Wr = np.asarray(params["Wr"])
    Wh = np.asarray(params["Wh"])
    Uz = np.asarray(params["Uz"])
    Ur = np.asarray(params["Ur"])
    Uh = np.asarray(params["Uh"])
    bz = np.asarray(params["bz"])
    br = np.asarray(params["br"])
    bh = np.asarray(params["bh"])

    def sig(x):
        return 1/(1+np.exp(-x))

    z = sig(x@Wz + h_prev@Uz + bz)
    r = sig(x@Wr + h_prev@Ur + br)
    c_h = np.tanh(x@Wh+(r*h_prev)@Uh+bh)

    h = (1-z)*h_prev + z*c_h

    return h
    
                  