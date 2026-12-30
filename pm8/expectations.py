"""Predict an action response in time, then revise using early sensor evidence."""
import numpy as np
from pm8.motor import BlockFit


class Expectation:
    def __init__(self,p,n):
        self.effects=BlockFit(p,n)
        self.temporal=BlockFit(n,n)
        self.sensory=BlockFit(n,p)
        self.residual=BlockFit(p,n)
        self.add=BlockFit(p,n)
        self.flat=BlockFit(p+n,n)
        self.now=BlockFit(p,n)
        self.saved=None
        self.last=np.zeros(n)

    def freeze_copy(self):
        self.saved=tuple(m.w.copy() for m in (self.temporal,self.sensory,self.residual))

    def block(self,x,mask):
        # Batch the consecutive predictions under fixed weights. The complete
        # observation at i first enters normal inference at i+1.
        z=self.effects.predict(x)
        prior_input=np.vstack([self.last,z[:-1]])
        f=self.temporal.predict(prior_input)
        expected=self.sensory.predict(f)
        early=x*mask
        delta=early-expected*mask
        corrected=f+self.residual.predict(delta)
        combined=np.column_stack([prior_input,early])
        wrong=f+self.residual.predict(early-np.roll(expected,1,axis=1)*mask)
        if self.saved is not None:
            t,s,r=self.saved
            old=prior_input@t[1:]+t[0]
            old=old+(early-(old@s[1:]+s[0])*mask)@r[1:]+r[0]
        else:old=corrected
        messages=np.stack([corrected,f+self.add.predict(early),self.flat.predict(combined),
                           self.now.predict(early),f,wrong,old,z],axis=1)
        return messages,(x,z,prior_input,f,early,delta,combined,expected)

    def learn(self,record,signed):
        x,z,h,f,early,delta,combined,_=record
        self.effects.observe(x,signed)
        self.temporal.observe(h,z)
        self.sensory.observe(z,x)
        self.residual.observe(delta,z-f)
        self.add.observe(early,z-f)
        self.flat.observe(combined,z)
        self.now.observe(early,z)
        self.last=z[-1].copy()
