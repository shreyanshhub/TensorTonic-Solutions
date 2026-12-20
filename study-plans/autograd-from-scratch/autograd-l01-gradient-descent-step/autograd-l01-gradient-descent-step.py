import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """

    updated = [values[i] - learning_rate*gradients[i] for i in range(len(values))]

    pred = [gradients[i]*(updated[i]-values[i]) for i in range(len(updated))]

    return (updated,float(sum(pred)))
    pass
