import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here

    out = np.zeros((seq_len,d_model))

    for i in range(seq_len):
        for j in range(d_model):
            if j%2 == 0:
                out[i][j] = np.sin(i/(base**(2*(j//2)/d_model)))
            else: 
                out[i][j] = np.cos(i/(base**(2*(j//2)/d_model)))

    return out