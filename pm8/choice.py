"""One outcome per reference group. Every row is an independent learning path."""
import numpy as np
from pm8.affiliation import dot,update,sensitivity


def features(x):
    a,b=x[...,0],x[...,1]
    return np.stack([a*a,np.sqrt(2.)*a*b,b*b],-1)


class Choice:
    def __init__(self,policy):
        self.policy=policy
        self.i=np.arange(len(policy))
        self.w=np.zeros((len(policy),4,3))

    def choose(self,x,h,random,cycle,reserve,autonomous):
        self.phi=features(x)
        bids=dot(self.w,self.phi)
        bids[self.policy<2]=0.
        strong=self.policy==2
        bids[strong]=dot(h[strong],h[strong])
        winner=bids.argmax(1)
        pick=np.where((self.policy==0)|((self.policy!=5)&reserve),random,winner)
        pick=np.where(self.policy==1,cycle,pick) if autonomous else random
        self.pick=pick
        return bids,pick

    def credit(self,surprise,benefit):
        i,k=self.i,self.pick
        x=self.phi[i,k]
        reward=np.where(self.policy==3,surprise,benefit)
        w=self.w[i,k]
        self.w[i,k]=update(w,x,(reward-dot(w,x))*(self.policy>=3))
