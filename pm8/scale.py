"""Select a shared output scale at a closed local refit, before quantization."""
import numpy as np
from pm8.cascade import Cascade, WIDTH
from pm8.relevance import apply

REFERENCE = WIDTH**-.5


def rms(x):
    return np.sqrt(np.mean(x*x))


def gain_for(policy, updated, values, old):
    if policy in ('free','freeze'):
        return 1.
    if policy=='weight':
        return REFERENCE / max(np.sqrt((updated**2).sum(1).mean()),1e-8)
    new = rms(apply(updated,values))
    if policy=='activity':
        return REFERENCE / max(new,1e-8)
    if policy=='matched':
        return rms(old) / max(new,1e-8)
    raise ValueError(policy)


class RegulatedCascade(Cascade):
    """Fold gain into the lower reader so issued histories and credit remain unchanged."""
    def __init__(self,policy):
        super().__init__()
        self.policy=policy

    def refit(self,lo,hi,x,history,a,b,y,freeze=False):
        if freeze:
            self.upper.update(hi,history,y)
            return 1.,None
        ret=self.update(lo,hi,x,history,b,y,'routed')
        if self.policy in ('free','freeze'):
            return 1.,ret
        old=apply(a,x) if self.policy=='matched' else None
        gain=gain_for(self.policy,self.lower.weights(lo),x,old)
        self.lower.reader*=gain
        return gain,ret
