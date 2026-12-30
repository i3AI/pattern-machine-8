"""One controlled address, queried before the command becomes an observation."""
import numpy as np
from pm8.contact import predict
from pm8.evidence import Ridge
from pm8.referral import Trials


class Candidate:
    def __init__(self,first,ranks,fixed):
        self.n=len(first)
        self.rows=np.arange(self.n)
        self.net=Trials(first)
        self.reader=Ridge(self.n,3)
        self.ranks=ranks
        self.fixed=fixed
        self.buffer=np.zeros((self.n,32,12,4))
        self.targets=np.zeros((self.n,32))

    def begin(self,t):
        if t%32:return
        if t%64==0:
            original=self.net.peers.copy()
            if t:
                # Keep all state on the fixed rows, including peer fits.
                state=(self.net.peers,self.net.stats,self.net.score,self.net.last)
                frozen=[u[self.fixed].copy() for u in state]
                self.net.promote()
                for u,old in zip(state,frozen):u[self.fixed]=old
            self.net.propose(np.zeros(self.n,int),self.ranks[:,t//64],np.zeros(self.n,int))
            if t:self.net.peers[self.fixed]=original[self.fixed]
        self.weights=self.net.weights(self.net.priority)
        self.mix=self.reader.issue()

    def query(self,t,history,commands):
        self.begin(t)
        own=np.column_stack([np.ones(self.n),history[:,0]])
        z=history[self.rows[:,None],self.net.peers]
        z=np.repeat(z[:,:,None,:],len(commands),axis=2)
        address=self.net.peers
        z[:,:,:,-1]=np.where(address[:,:,None]>=8,commands.T[(address-8).clip(min=0)],z[:,:,:,-1])
        private,d=predict(np.broadcast_to(own[:,None],(self.n,len(commands),5)),z,*self.weights)
        return private+(d.swapaxes(1,2)@self.mix[...,None])[...,0]

    def record(self,t,h,y):
        sl=slice(t%32,t%32+h.shape[1])
        self.buffer[:,sl]=h
        self.targets[:,sl]=y
        if sl.stop!=32:return
        x=np.concatenate([np.ones((self.n,32,1)),self.buffer[:,:,0]],axis=2)
        z=self.buffer.swapaxes(1,2)[self.rows[:,None],self.net.peers]
        private,d=predict(x,z,*self.weights)
        self.reader.observe(d.swapaxes(1,2),self.targets-private)
        self.net.resolve(t//32,self.net.priority,x,z,self.targets,private,d)
