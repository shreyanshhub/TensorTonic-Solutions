def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here

    def f(a,b,c,x0):
        return a*x0**2 + b*x0 + c 

    def grad(x):
        return 2*a*x + b

    for i in range(steps):
        x0 = x0 - lr*grad(x0)

    return x0
    pass