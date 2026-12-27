def local_vjp(operation: str, inputs: list, output: float, upstream_gradient: float) -> list:
    """
    Returns a list of float gradient contributions in input order.
    """
    out = []
    if operation == "add":
        out += [upstream_gradient,upstream_gradient]
    if operation == "mul":
        out += [upstream_gradient*inputs[1],upstream_gradient*inputs[0]]
    if operation == "tanh":
        out += [upstream_gradient*(1-output**2)]

    return out
