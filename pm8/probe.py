"""Project a passive vector onto individually sampled responses to reversible pulses."""
import numpy as np
from pm8.substitute import Bank

# Last two policies, Raw and Idle, have no effect estimates.
POLICIES=['Predict','Change','Wrong','Sweep','Random','Hold','Every','Raw','Idle']

class Probes:
    def __init__(self,m,d):
        self.m,self.d=m,d
        self.columns=np.zeros((m,7,d,2*d))
        self.last=np.full((m,7,d),-1)
        self.clock=Bank(m*3*d,2,1)
        self.history=np.zeros((m,3,d,2))
        self.starts=[]
        self.values=[]

    def choose(self,t,x,random,hold):
        m,d=self.m,self.d
        now=np.einsum('mpdk,mk->mpd',self.columns,x)
        prior=self.clock(self.history.reshape(-1,1,2)).reshape(m,3,d)
        prior[:,1]=self.history[:,1,:,0]
        priority=np.abs(now[:,:3]-prior)
        priority[:,2]=np.roll(priority[:,2],1,axis=1)
        pick=np.full((m,7),t%d)
        if t>=d:
            pick[:,:3]=priority.argmax(2) if t%4 else self.last[:,:3].argmin(2)
            pick[:,4]=random
            if hold:pick[:,5]=-1
            pick[:,6]=-2
        use=(pick[:,:,None]==np.arange(d))|(pick[:,:,None]==-2)
        self.last[use]=t
        self.starts.append(self.history)
        return now,prior,pick,use

    def sense(self,x,change,sign,use):
        sensed=change*sign[:,None,None]
        np.copyto(self.columns,sensed[:,None],where=use[...,None])
        value=np.einsum('mpdk,mk->mpd',self.columns,x)
        self.values.append(value[:,:3])
        self.history=np.stack((value[:,:3],self.history[...,0]),axis=-1)
        return value

    def learn(self):
        x=np.stack(self.starts,axis=3).reshape(self.m*3*self.d,-1,2)
        y=np.stack(self.values,axis=3).reshape(self.m*3*self.d,-1,1)
        self.clock.observe(x,y)
        self.starts.clear()
        self.values.clear()
