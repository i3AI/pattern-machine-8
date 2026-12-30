"""Three active edges. A trial lasts two blocks so it can predict once before selection."""
import numpy as np
from pm8.contact import Receivers


def skip(rank,excluded):
    """Map an integer rank into the complement of a short set."""
    idx=rank.copy()
    for v in np.sort(excluded,axis=1).T:
        idx+=idx>=v
    return idx


class Trials(Receivers):
    def __init__(self,first):
        self.peers=np.column_stack([first,np.zeros(len(first),int)])
        super().__init__(np.broadcast_to(np.arange(3),self.peers.shape),slots=3)

    def promote(self):
        i=self.row
        order=np.argsort(-self.score,axis=1,kind='stable')[:,:2]
        for v in (self.peers,self.stats,self.score,self.last):
            v[:,:2]=v[i,order]
            v[:,2]=0

    def propose(self,own,rank,offset,source=None):
        banned=np.column_stack([own,self.peers[:,:2]])
        draw=skip(rank,banned-offset[:,None])+offset
        accepted=np.zeros(len(own),bool)
        if source is not None:
            for v in self.peers[source,:2].T:
                ok=(v[:,None]!=banned).all(1)&~accepted
                draw[ok]=v[ok]
                accepted|=ok
        self.peers[:,2]=draw
        return accepted
