import numpy as np

def exp_power_backward(x: float, exponent: float, upstream_gradient: float) -> tuple:
    """
    Returns a tuple of exp output, exp gradient, power output, and power gradient.
    """
    exp_out = np.exp(x)
    exp_grad = upstream_gradient*exp_out

    power_out = x**exponent 
    power_grad = upstream_gradient*exponent*(x**(exponent-1)) if exponent != 0 else 0.0

    return exp_out,exp_grad,power_out,power_grad
    pass
