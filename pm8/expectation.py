"""A forecast from past cycles and a local map between two message sources."""
import numpy as np
from pm8.credit import condition
from pm8.unit import bias, code, features, quant


def cycle_history(messages, indices, period, cycles=5):
    # Even the last position uses only completed cycles.
    window = messages[indices[:,None] - period*np.arange(1,cycles+1)]
    return features(window.reshape(len(indices), -1))


def anticipate(inputs, projection, readout):
    return quant(bias(quant(code(inputs,projection))) @ readout)


def mixture(*groups, energy=True):
    x = np.column_stack(groups)
    if not energy:
        return bias(x)
    return bias(np.column_stack([x]+[x*(a*a).mean(1,keepdims=True) for a in groups]))


def revise(original, expectation, partner, weights, energy=True):
    return quant(mixture(original,condition(expectation,partner),energy=energy) @ weights)
