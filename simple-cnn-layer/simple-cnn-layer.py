import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    # Write code here

    x = np.asarray(x)
    w = np.asarray(W)
    b = np.asarray(b)

    N, C_in,H, W = x.shape
    C_out, _,KH,KW = w.shape

    out_h = H-KH+1
    out_w = W-KW+1

    out = np.zeros((N,C_out,out_h,out_w))

    for n in range(N):
        for c in range(C_out):
            for i in range(out_h):
                for j in range(out_w):
                    patch = x[n, :, i:i+KH, j:j+KW]
                    out[n, c, i, j] = np.sum(patch * w[c]) + b[c]

    return out
    
    pass