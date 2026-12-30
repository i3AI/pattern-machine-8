"""Learn predictions of action effects from a pair of acting processes."""
import numpy as np
from pm8.motor import BlockFit


class Pair:
    def __init__(self, n, p, rule):
        self.rule=rule
        self.last=np.zeros(n)
        self.history=[BlockFit(n,n) for _ in range(2)]
        self.sender=BlockFit(p,n)
        self.reader=BlockFit(n,n)
        self.time=BlockFit(n,n)
        self.returned=BlockFit(n,p)
        self.revise=BlockFit(p,n)

    def issue(self,x,mask):
        # Block-vectorized with immutable weights. No full reading reaches
        # this row's early prediction, even through the temporal input.
        z=self.sender.predict(x)
        history=np.vstack([self.last,z[:-1]])
        f=self.time.predict(history)
        expected=self.returned.predict(f)
        delta=(x-expected)*mask
        early=f+self.revise.predict(delta)
        self.trace=(x,z,history,f,delta)
        self.last=z[-1].copy()
        return np.stack([early,self.reader.predict(early)]),expected

    def teach(self,prev,a,g,y,b,initial,hidden):
        x,z,history,f,delta=self.trace
        if self.rule=='Fixed' and hidden:return
        self.time.observe(history,z)
        self.returned.observe(z,x)
        self.revise.observe(delta,z-f)
        for j in range(1 if hidden else 2):
            code=x if j==0 else z
            fit=self.sender if j==0 else self.reader
            baseline=y[j]
            residual=y[j]-b[j]
            target=a[j]*residual
            if self.rule=='Separate':
                estimate=z if j==0 else fit.predict(code)
                baseline=baseline-a[j]*estimate
                target=estimate+a[j]*(residual-a[j]*estimate)
            elif self.rule in ('Surprise','Shadow') and not initial:
                target=(a[j]-.75*g[j])*residual/(.25+.1875*g[j]**2)
            self.history[j].observe(prev[j],baseline)
            fit.observe(code,target)
