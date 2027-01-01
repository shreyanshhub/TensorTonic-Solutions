import numpy as np

def rnn_step_backward(dh: list, cache: list) -> dict:
    """
    Returns a dictionary with dx_t, dh_prev, dW, dU, and db.
    """
    # Write code here
    x_t = np.asarray(cache[0])
    h_prev = np.asarray(cache[1])
    h_t = np.asarray(cache[2])
    W = np.asarray(cache[3])
    U = np.asarray(cache[4])
    b = np.asarray(cache[5])

    dx_t = dh*(1-h_t**2)@W
    dh_prev = dh*(1-h_t**2)@U
    dW = np.outer(dh*(1-h_t**2), x_t)
    dU = np.outer(dh*(1-h_t**2), h_prev)
    db = dh*(1-h_t**2)

    return {"dx_t":dx_t,"dh_prev":dh_prev,"dW":dW,"dU":dU,"db":db}
    
    
    pass