import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here

    x = np.asarray(x)

    if rng is None:
        r = np.random.random(x.shape)
    else:
        r = rng.random(x.shape)

    pattern = np.where(r<1-p,1/(1-p),0)
    output = x*pattern 

    return output,pattern
    pass