"""One predictive population on regular readings or local arrivals.

A row is one unit. Columns are local event numbers. Wall times only
index the last values available from a neighbor at each local event.
"""
import numpy as np
from pm8.contact import predict,fit
from pm8.referral import Trials
from pm8.evidence import Ridge

B=32
def windows(x):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(3,0))),4,axis=1)


def clock(x,fast,regular=False):
    m,t=fast.shape
    if regular:
        return np.tile(np.arange(t+1)//8,(m,1))
    total=np.zeros(m)
    level=np.ones(m)
    events=np.zeros((m,t+1),dtype=np.int32)
    age=np.zeros(m,dtype=int)
    for j in range(1,t+1):
        err=abs(x[:,j]-fast[:,j-1])
        age+=1
        total+=err/np.maximum(.05,level)
        close=(total>=8)|(age>=16)
        events[:,j]=events[:,j-1]+close
        total[close]=0
        age[close]=0
        level=.98*level+.02*err
    return events


def packets(x,events):
    i,t=np.nonzero(np.diff(events))
    t=t+1
    count=events[:,-1]
    stop=np.full((len(x),count.max()+1),x.shape[1]-1,int)
    stop[:,0]=0
    stop[i,events[i,t]]=t
    sums=np.cumsum(x,axis=1)
    values=np.diff(np.take_along_axis(sums,stop,axis=1))/np.maximum(1,np.diff(stop))
    return values,stop[:,1:]


def population(x,n,draw,times=None,events=None,fixed=False,inspect=None):
    m,L=x.shape
    regular=times is None
    origins=L-1 if regular else L
    blocks=(origins+B-1)//B
    pads=blocks*B+1-L
    arr=np.pad(x,((0,0),(0,pads)))
    hist=windows(arr)
    peer_hist=np.pad(hist,((0,0),(1,0),(0,0)))
    if not regular:times=np.pad(times,((0,0),(0,pads)),mode='edge')
    first,ranks=draw
    net=Trials(first)
    reader=Ridge(m,3)
    i=np.arange(m)
    base=i//n*n
    forecast=np.zeros((m,blocks*B))
    own=np.zeros_like(forecast)
    links=np.empty((m,blocks,3),'u1')
    full=None if regular else np.zeros((m,blocks*B,16))
    for b in range(blocks):
        if b%2==0 and (not fixed or b==0):
            if b:net.promote()
            net.propose(i%n,ranks[:,b//2],np.zeros(m,int))
        links[:,b]=net.peers
        ix=np.arange(b*B,(b+1)*B)
        endpoints=base[:,None,None]+net.peers[:,:,None]
        number=ix+1 if regular else events[endpoints,times[:,None,ix]]
        z=peer_hist[endpoints,number]
        a=np.concatenate([np.ones((m,B,1)),hist[:,ix]],2)
        private,d=predict(a,z,*net.weights(net.priority))
        f=private+(d.swapaxes(1,2)@reader.issue()[...,None])[...,0]
        own[:,ix]=private
        forecast[:,ix]=f
        if not regular:full[:,ix]=np.concatenate([hist[:,ix],z.swapaxes(1,2).reshape(m,B,12)],2)
        if inspect is not None:inspect(b,net.peers,a,z,private,d,f)
        y=arr[:,ix+1]
        reader.observe(d.swapaxes(1,2),y-private)
        net.resolve(b,net.priority,a,z,y,private,d)
    return forecast[:,:origins],own[:,:origins],links,full


def hold(a,numbers):
    padded=np.pad(a,[(0,0),(1,0)]+[(0,0)]*(a.ndim-2))
    return padded[np.arange(len(a))[:,None],numbers[:,:-1]]


def correct(x,fast,messages):
    """Additional evidence relative to an identical fit with local inputs only."""
    m,t=fast.shape
    features=windows(x)
    out=np.zeros((m,t,len(messages)))
    stats=[np.zeros((m,6+v.shape[2],6+v.shape[2])) for v in messages]
    for b in range(0,t,B):
        ix=slice(b,b+B)
        a=np.concatenate([np.ones((m,B,1)),features[:,ix]],2)
        target=(x[:,b+1:b+B+1]-fast[:,ix])[:,:,None]
        own=fit(stats[0][...,[0,1,2,3,4,-1],:][...,[0,1,2,3,4,-1]])
        for j,v in enumerate(messages):
            w=fit(stats[j])
            w[:,:5]-=own
            data=np.concatenate([a,v[:,ix],target],2)
            out[:,ix,j]=(data[:,:,:-1]@w[...,None])[...,0]
            stats[j]=.8*stats[j]+data.swapaxes(1,2)@data
    return out
