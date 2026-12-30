"""One simultaneous command from signed requests along existing predictive contacts."""
import numpy as np
from pm8.contact import predict
from pm8.evidence import Ridge
from pm8.referral import Trials


def decide(v,h):
    # Idle wins a tie against either sign.
    return (np.sign(v)*(2*np.abs(v)>h)).astype('i1')


def sparse(base,slots,slopes,goal,requested):
    """Rows are independent populations, columns are levels. Negative slots are sensory."""
    n=base.shape[1]
    error=(goal-base)*requested
    pick=np.abs(error).argmax(1)
    use=(slots>=0)
    dest=(np.arange(len(base))[:,None,None]*n+slots.clip(min=0)).ravel()
    def total(x):
        return np.bincount(dest,(use*x).ravel(),minlength=base.size).reshape(base.shape)
    v=slopes*error[:,:,None]
    h=slopes**2*requested[:,:,None]
    single=(np.arange(n)[None,:]==pick[:,None])[:,:,None]
    return decide(total(v),total(h)),decide(total(v*single),total(h*single))


def dense(base,J,goal,requested):
    return decide(np.einsum('bi,bij->bj',(goal-base)*requested,J),
                  np.einsum('bi,bij->bj',requested,J**2))


class Population:
    """An ordinary regular-clock predictor with a reverse channel on current inputs."""
    def __init__(self,first,ranks,n):
        self.n=n
        self.net=Trials(first)
        self.reader=Ridge(len(first),3)
        self.ranks=ranks
        self.row=np.arange(len(first))
        self.home=self.row%n
        self.world=self.row//n

    def begin(self,b):
        if b%2==0:
            if b:self.net.promote()
            self.net.propose(self.home,self.ranks[:,b//2],np.zeros_like(self.home))
        self.fit=self.net.weights(self.net.priority)
        self.mix=self.reader.issue()
        self.slots=self.net.peers-self.n
        self.slope=self.fit[1][:,:,8]*self.mix*(self.slots>=0)
        self.peers=(self.world[:,None],self.net.peers)

    def idle(self,h):
        # h holds previous means and the last three commands followed by zero.
        x=np.column_stack([np.ones(len(self.home)),h[self.world,self.home]])
        z=h[self.peers]
        prior,d=predict(x[:,None],z[:,:,None],*self.fit)
        return (prior[:,0]+(d[:,:,0]*self.mix).sum(1)).reshape(-1,self.n)

    def learn(self,b,h,y):
        x=np.concatenate([np.ones((len(self.row),32,1)),h[self.world,self.home]],2)
        z=h[self.peers]
        prior,d=predict(x,z,*self.fit)
        self.reader.observe(d.swapaxes(1,2),y-prior)
        self.net.resolve(b,self.net.priority,x,z,y,prior,d)
