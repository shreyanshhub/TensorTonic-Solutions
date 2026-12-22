import torch

def unet_bottleneck(x: torch.Tensor, kernel1: torch.Tensor, bias1: torch.Tensor,
                    kernel2: torch.Tensor, bias2: torch.Tensor) -> torch.Tensor:
    """
    Returns the bottleneck features with shape (B, H, W, C_out) and the dtype of x.
    """

    


    bias1 = torch.as_tensor(bias1,dtype=x.dtype)
    bias2 = torch.as_tensor(bias2,dtype=x.dtype)

    kernel1 = torch.as_tensor(kernel1,dtype=x.dtype)
    kernel2 = torch.as_tensor(kernel2,dtype= x.dtype)

    x = x.permute(0,3,1,2)
    kernel1 = kernel1.permute(3,2,0,1)
    kernel2 = kernel2.permute(3,2,0,1)
    k1 = kernel1.shape[-1]
    k2 = kernel2.shape[-1]
    
    Z = torch.relu(torch.nn.functional.conv2d(x,weight=kernel1,bias=bias1,padding=k1//2))
    Y = torch.relu(torch.nn.functional.conv2d(Z,weight=kernel2,bias=bias2,padding=k2//2))

    Y = Y.permute(0,2,3,1)

    return Y