"""Choosing one observation in a finite window, with feedback after the action."""
from collections import deque
import numpy as np
from pm8.unit import bias, features, ridge


def thresholds(scores, horizon):
    # At the last opportunity the action is compulsory.
    out = np.full(horizon,-np.inf)
    for j in range(horizon-2,-1,-1):
        out[j] = np.maximum(scores,out[j+1]).mean()
    return out


def stop(scores, wait, explore, uniform):
    # Arrays batch independent windows. A later score cannot change a prior stop.
    result = np.full(len(scores),scores.shape[1]-1)
    open_rows = ~explore.copy()
    result[explore] = uniform[explore]
    for k,bound in enumerate(wait[:-1]):
        take = open_rows & (scores[:,k]>=bound)
        result[take] = k
        open_rows[take] = False
    return result


class Request:
    """Retain previous opportunities plus only the credit actually supplied."""
    def __init__(self, rule, batches=8):
        self.rule = rule
        self.memory = deque(maxlen=batches)
        self.coef = None

    def add(self, inputs, chosen, feedback):
        # Error prediction and the explicitly privileged policy receive all rows.
        if feedback is None:
            rows = None
        elif feedback.ndim==1:
            rows = inputs[np.arange(len(chosen)),chosen]
        else:
            rows = inputs.reshape(-1,inputs.shape[-1])
        self.memory.append((inputs,rows,feedback))

    def policy(self):
        past = np.concatenate([v[0] for v in self.memory])
        if self.rule not in ('faint','surprise') and (self.rule!='frozen' or self.coef is None):
            rows=np.concatenate([v[1] for v in self.memory])
            credit=np.concatenate([v[2].ravel() for v in self.memory])
            self.coef=ridge(bias(features(rows)),credit)
        return thresholds(self.score(past),past.shape[1])

    def score(self,x):
        if self.rule=='faint':
            return -x[:,:,2]
        if self.rule=='surprise':
            return x[:,:,4]
        flat=x.reshape(-1,x.shape[-1])
        return (bias(features(flat)) @ self.coef).reshape(x.shape[:2])
