import math

def log_transform(values: list) -> list:
    """
    Returns the log1p-transformed values. Rounding to four decimals is optional.
    """
    # Write code here
    return [math.log1p(i) for i in values]
    pass