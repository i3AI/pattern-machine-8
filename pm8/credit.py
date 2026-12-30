"""Local teaching across two incoming connections to a listener."""
import numpy as np
from pm8.message import Message, Projection
from pm8.unit import quant


def initial(inputs, rng):
    local = Projection(inputs)
    basis = np.linalg.qr(rng.normal(size=(inputs.shape[1], 2)))[0]
    return local.mu, local.w @ basis


def condition(error, partner):
    """Both inputs are two-coordinate messages from the same prediction origin."""
    return quant((error[:, :, None] * partner[:, None, :]).reshape(len(error), -1))


def learn(inputs, returned, anchor=None):
    local = Message()
    local.first = anchor
    local.update(inputs, returned)
    return local.transform
