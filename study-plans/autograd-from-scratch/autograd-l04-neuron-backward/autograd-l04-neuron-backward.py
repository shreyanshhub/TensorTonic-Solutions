import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """

    y = torch.tanh(bias+weights@inputs)

    delta = upstream_gradient*(1-torch.square(y))

    x_grad = delta*weights
    w_grad = delta*inputs 
    b_grad = delta 

    return (y,x_grad,w_grad,b_grad)
    pass
