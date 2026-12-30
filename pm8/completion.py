"""Local downward prediction from a sibling and an independently estimated parent."""
import numpy as np
from pm8.unit import bias, features, ridge, quant


class Completion:
    def __init__(self, left, right, parent, peers):
        self.inverse = ridge(bias(features(np.column_stack((left, parent)))), right)
        self.maps = np.stack([ridge(bias(z), parent) for z in peers])

    def select(self, peers, parent):
        error = np.stack([bias(z) @ m - parent for z, m in zip(peers, self.maps)])
        self.cost = (error**2).sum(-1).mean(1)
        self.pick = int(self.cost.argmin())

    def context(self, peers):
        return bias(peers[self.pick]) @ self.maps[self.pick]

    def predict(self, left, context):
        return quant(bias(features(np.column_stack((left, context)))) @ self.inverse)
