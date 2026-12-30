import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    weights = list(weights)      
    biases = list(biases)
    history = []

    for i in range(steps):

     
        H = [inputs]
        for W, b in zip(weights, biases):
            H.append(torch.tanh(H[-1] @ W.T + b))

        pred = H[-1][:, 0]
        loss = torch.sum((pred - targets) ** 2)
        history.append(loss)

      
        delta = 2 * (pred - targets).reshape(-1, 1) * (1 - H[-1] ** 2)

        for l in range(len(weights) - 1, -1, -1):
            grad_w = delta.T @ H[l]
            grad_b = delta.sum(dim=0)

           
            delta = (delta @ weights[l]) * (1 - H[l] ** 2)

            weights[l] = weights[l] - learning_rate * grad_w
            biases[l] = biases[l] - learning_rate * grad_b


    pred = inputs
    for W, b in zip(weights, biases):
        pred = torch.tanh(pred @ W.T + b)
    pred = pred[:, 0]
    loss = torch.sum((pred - targets) ** 2)

    return (pred, loss, weights, biases, history)
