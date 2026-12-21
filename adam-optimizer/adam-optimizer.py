import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    # Write code here
    param_ = np.asarray(param)
    m_ = np.asarray(m)
    v_ = np.asarray(v)
    g_ = np.asarray(grad)

    m_ = beta1*m_ + (1-beta1)*g_ 
    v_ = beta2*v_ + (1-beta2)*np.square(g_)
    m_c = m_/(1-beta1**t)
    v_c = v_/(1-beta2**t)

    param_ = param_ - lr*m_c/(np.sqrt(v_c)+eps)

    return (param_,m_,v_)
    pass