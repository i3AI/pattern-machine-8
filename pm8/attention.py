"""One forecast request at a time, with credit from later local observations."""
from collections import deque
import numpy as np
from pm8.unit import bias, features, ridge


class Attention:
    def __init__(self):
        self.memory = deque(maxlen=64)
        self.weights = np.zeros((2, 3))

    def estimate(self, surprise):
        x = bias(features(surprise[:, None]))
        return np.sum(x * self.weights, axis=1)

    def update(self, channel, surprise, original, requested, later, scale):
        benefit = ((original-later) @ (original-later) -
                   (requested-later) @ (requested-later)) / scale
        self.memory.append((channel, surprise, benefit))
        samples = np.array(self.memory)
        for k in range(2):
            chosen = samples[samples[:, 0] == k]
            if len(chosen):
                self.weights[k] = ridge(bias(features(chosen[:, 1:2])), chosen[:, 2])
            else:
                self.weights[k] = 0.
        return benefit
