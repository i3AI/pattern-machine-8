"""Conditional response forecasts exchanged between predictive units."""
import numpy as np
from pm8.motor import BlockFit
from pm8.requests import decide


class Effects:
    def __init__(self,p,n):
        self.base=BlockFit(n,n)
        self.private=BlockFit(p,n)
        self.ordinary=BlockFit(p,n)
        self.joint=BlockFit(n*2,n)
        self.relay=BlockFit(n,n)
        self.passive=BlockFit(n,n)
        self.blind=BlockFit(0,n)
        self.latent=BlockFit(3,n)
        self.seen=np.zeros(p,bool)
        self.cues=np.eye(p)

    def issue(self,other,previous,ids,latent):
        # Each request has a distinct sensory cue. Only Near needs the full peer table.
        b=self.base.predict(previous)
        mine=self.private.predict(self.cues)
        peer=other.private.predict(self.cues)
        own=mine[ids]
        msg=peer[ids]
        passive=other.ordinary.predict(self.cues[ids])
        together=np.column_stack([own,msg])
        inputs=[(self.joint,together),(self.relay,msg),(self.passive,passive),
                (self.blind,own[:,:0]),(self.latent,latent)]
        if self.seen.any():
            d=((peer[:,None]-peer[None])**2).sum(-1)
            d[:,~self.seen]=np.inf
            near=mine[d.argmin(1)[ids]]
        else:near=np.zeros_like(own)
        joint,relay,plain,blind,oracle=[net.predict(x) for net,x in inputs]
        wrong=self.relay.predict(peer[(ids+1)%len(peer)])
        s=np.stack([joint,relay,own,plain,blind,wrong,near,oracle,joint,joint],axis=1)
        return b,s,inputs

    def learn(self,previous,ids,cmd,observed,b,inputs):
        target=cmd*(observed-b)
        self.base.observe(previous,observed)
        self.ordinary.observe(self.cues[ids],observed)
        self.private.observe(self.cues[ids],target)
        for net,x in inputs:net.observe(x[:len(cmd)],target)
        self.seen[ids]=True

    @staticmethod
    def choose(b,s,goal,cmd):
        a=decide((goal[:,None]-b[:,None])*s,s*s)
        a[:,-2]=0
        a[:,-1]=cmd
        return a
