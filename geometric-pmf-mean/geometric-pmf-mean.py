import numpy as np

def geometric_pmf_mean(k: list, p: float) -> dict:
    """
    Returns a dictionary with pmf and mean.
    """
    # Write code here

    pmf = np.array([((1-p)**(i-1))*p for i in k])
    mean = 1/p
    return {"pmf":pmf,"mean":mean}
    pass