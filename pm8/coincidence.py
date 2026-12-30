"""Screen delayed input interactions using only completed local forecast errors."""
import numpy as np


def against_many(current, delayed, error):
    # One row per origin, with shape [T,2] against [T,K,2].
    # Return separate squared tensor norms for each candidate.
    product = (current[:,:,None]*error[:,None,:]).reshape(len(error),4)
    cross = product.T @ delayed.reshape(len(error),-1) / len(error)
    return (cross.reshape(4,-1,2)**2).sum((0,2))


def pool_screen(x, error, signs):
    # x includes four history ticks. Expected working storage for a streaming
    # implementation is K x 4 x 8 sums plus the four delayed readings.
    mean = (x.transpose(0,2,1) @ signs)/np.sqrt(len(signs))
    out = []
    for lag in range(1,5):
        out.append(against_many(mean[4-lag:-lag],x[4:],error))
    return np.stack(out,axis=1)


def confirm(x, error, first):
    keep = np.flatnonzero(np.arange(x.shape[1]) != first)
    out = np.full((x.shape[1],4),-1.)
    for lag in range(1,5):
        out[keep,lag-1] = against_many(x[4:,first],x[4-lag:-lag][:,keep],error)
    return out


def exhaustive(x,error):
    """All ordered address pairs. Two matrix products per delay, including diagonals."""
    n,k = x.shape[:2]
    scores = np.zeros((k,k,4))
    current = x[4:].reshape(n-4,2*k)
    for lag in range(1,5):
        past = x[4-lag:-lag].reshape(n-4,2*k)
        for e in error.T:
            cov = ((current*e[:,None]).T @ past)/len(e)
            scores[:,:,lag-1] += (cov.reshape(k,2,k,2)**2).sum((1,3))
        np.fill_diagonal(scores[:,:,lag-1],-1.)
    return scores


def sample_pairs(k,rng):
    # Sample ordered distinct indices without constructing the K by K grid.
    selected = set()
    while len(selected)<k-1:
        a,b = rng.integers(k,size=2)
        if a!=b:
            selected.add((int(a),int(b)))
    return np.array(sorted(selected))
