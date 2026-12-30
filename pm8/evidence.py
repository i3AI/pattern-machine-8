"""Second-stage additive prediction from locally issued corrections."""
import numpy as np
from pm8.contact import fit


def features(d):
    """Last two axes index issue time and ranked input. All sums are prefixes."""
    partner=np.roll(d,-1,-1)
    energy=np.cumsum(d*d+partner*partner,axis=-2)
    agree=np.divide(2*np.cumsum(d*partner,axis=-2),energy,
                    out=np.zeros_like(d),where=energy>0)
    high=np.maximum(0,np.maximum(agree,np.roll(agree,1,-1)))
    return np.concatenate((d,d*high),axis=-1)


class Ridge:
    def __init__(self,n,dim):
        self.stats=np.zeros((n,dim+1,dim+1))

    def issue(self):
        return fit(self.stats)

    def observe(self,x,y):
        samples=np.concatenate((x,y[...,None]),axis=-1)
        self.stats=.8*self.stats+samples.swapaxes(-1,-2)@samples
