import numpy as np

def chi2_independence(C: list) -> dict:
    """
    Returns a dictionary with chi2 and expected.
    """
    # Write code here
    c = np.asarray(C)

    E = np.zeros(c.shape)
    N = np.sum(c)
    x = 0 
    for i in range(len(C)):
        for j in range(len(C[i])):
            R_i = np.sum(c[i,:])
            C_j = np.sum(c[:,j])
            E[i,j] = R_i*C_j/N 
            x += (c[i,j] - E[i,j])**2/E[i,j]

    return {'chi2':x,"expected":E}
    
    
    pass