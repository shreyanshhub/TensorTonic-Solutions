import torch

def neuron_gradient_check(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, h: float) -> tuple:
    """
    Returns five tensors: analytic/numerical weight gradients, analytic/numerical bias gradients, maximum error.
    """
    y = torch.tanh(weights @ inputs + bias)

  
    a_w_grad = (1 - y**2) * inputs
    a_b_grad = 1 - y**2

 
    n_w_grad = torch.zeros_like(weights)
    for i in range(len(weights)):
        w_new = weights.clone()
        w_new[i] += h
        n_w_grad[i] = (torch.tanh(w_new @ inputs + bias) - y) / h

    
    n_b_grad = (torch.tanh(weights @ inputs + bias + h) - y) / h

   
    err1 = a_w_grad - n_w_grad
    err2 = a_b_grad - n_b_grad
    all_err = torch.cat([err1, err2.reshape(1)])
    m_err = all_err.abs().max()

    return (a_w_grad, n_w_grad, a_b_grad, n_b_grad, m_err)