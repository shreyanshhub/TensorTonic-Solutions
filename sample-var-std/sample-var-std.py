import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    x = np.asarray(x)
    var = np.sum((x-np.mean(x))**2)/(len(x)-1)
    s = np.sqrt(var)

    return {"variance":var,"standard_deviation":s}
    pass