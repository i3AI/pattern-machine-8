"""Local contact trials and a fixed budget of retained predictive links."""
from itertools import combinations
import numpy as np
from pm8.message import Message
from pm8.unit import features, ridge, bias, quant

EPOCH = 2048
TRAIN = 1024
CHECK = 1536


def history(stream, origins):
    window = stream[origins[:,None]-np.arange(5)]
    return features(window.reshape(len(origins),-1))


class Link:
    def __init__(self, stream, origins, error, scale, birth):
        self.birth = birth
        self.encoder = Message()
        self.encoder.update(history(stream,origins[:TRAIN]), quant(error[:TRAIN]/scale))
        z = self.encoder.emit(history(stream,origins[TRAIN:CHECK]))
        self.head = ridge(bias(z), error[TRAIN:CHECK])

    def correction(self, stream, origins):
        z = self.encoder.emit(history(stream,origins))
        return bias(z) @ self.head


def choose(active, corrections, residual, marginal=False):
    """Only just-completed validation outcomes are available for selection."""
    denominator = max(1e-12, np.mean(residual**2))
    def gain(pred):
        return 1-np.mean((residual-pred)**2)/denominator
    best, cost = (), np.inf
    for size in range(3):
        for keys in combinations(corrections, size):
            benefit = (sum(gain(corrections[k]) for k in keys) if marginal
                       else gain(sum(corrections[k] for k in keys)))
            penalty = .03 * (size + len(set(keys)^set(active)))
            if penalty-benefit < cost:
                best, cost = keys, penalty-benefit
    return best


class Neighborhood:
    def __init__(self, count, marginal=False):
        self.active = {}
        self.cursor = 0
        self.count = count
        self.marginal = marginal

    def predict(self, streams, origins):
        result = np.zeros((len(origins),2))
        for k,link in self.active.items():
            result += link.correction(streams[k], origins)
        return result

    def update(self, streams, origins, residual, scale):
        while self.cursor in self.active:
            self.cursor = (self.cursor+1) % self.count
        k = self.cursor
        self.cursor = (k+1) % self.count
        probe = Link(streams[k], origins, residual, scale, int(origins[0]))
        available = {**self.active,k:probe}
        pred = {j:link.correction(streams[j],origins[CHECK:]) for j,link in available.items()}
        selected = choose(self.active,pred,residual[CHECK:],self.marginal)
        self.active = {j:available[j] for j in selected}
        return k
