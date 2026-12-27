import numpy as np

def pca_projection(X: list, k: int) -> list:
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=0)               
    C = X.T @ X / (len(X) - 1)           

    _, V = np.linalg.eigh(C)               
    W = V[:, ::-1][:, :k]                

    W = W * np.sign(W[np.abs(W).argmax(axis=0), range(k)])

    return (X @ W).tolist()