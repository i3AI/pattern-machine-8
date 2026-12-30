"""Learn a small predictive message from delayed local evidence."""
import numpy as np
from pm8.unit import code, quant


def whiten(a):
    lam, u = np.linalg.eigh(a.T @ a / len(a))
    return (u / np.sqrt(lam+.001)) @ u.T


class Projection:
    """One closed block of local observations, possibly used by several outlets."""
    def __init__(self, x):
        self.mu = x.mean(0)
        self.centered = x-self.mu
        self.w = whiten(self.centered)

    def fit(self, *groups, width=2):
        # Each group is whitened independently. Concatenating before passing it
        # here instead removes correlations across groups as well.
        parts = []
        x = self.centered
        for group in groups:
            y = group-group.mean(0)
            parts.append(self.w @ (x.T @ y / len(x)) @ whiten(y))
        c = np.column_stack(parts)
        return self.mu, self.w @ np.linalg.svd(c, full_matrices=False)[0][:, :width]


def project(x, future):
    return Projection(x).fit(future)


class Message:
    def __init__(self):
        self.first = self.transform = None

    def update(self, inputs, outcomes):
        self.align(inputs, project(inputs, outcomes))

    def align(self, inputs, projection):
        mu, p = projection
        if self.first is None:
            self.first = mu, p
        else:
            current = (inputs-mu) @ p
            anchor = (inputs-mu) @ self.first[1]
            u, _, v = np.linalg.svd(current.T @ anchor)
            p = p @ (u @ v)
        self.transform = mu, p

    def emit(self, inputs):
        return quant(code(inputs, self.transform))
