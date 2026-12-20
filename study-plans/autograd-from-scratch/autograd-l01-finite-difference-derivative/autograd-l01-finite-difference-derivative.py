import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """

    def f(coefficients,x):
          return sum([coefficients[i]*(x)**i for i in range(len(coefficients))])

    diff = f(coefficients,x+h) - f(coefficients,x)
    slope = float(diff/h)
    val = float(f(coefficients,x))
    val_ = float(f(coefficients,x+h))

    return (val,val_,slope)
    
    pass
