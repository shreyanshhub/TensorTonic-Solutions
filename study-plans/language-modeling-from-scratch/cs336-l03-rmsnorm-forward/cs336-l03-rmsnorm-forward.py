import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns the RMS-normalized tensor with the same shape and dtype as x.
    """
    pass
    v = x/torch.sqrt(x.square().mean(dim=-1,keepdim=True) + epsilon)
    t = v*g
    print(x.dtype,t.dtype)
    return v*g
