"""Local one-pass composition of retrieved short linear forecasts."""
import numpy as np
from pm8.contact import fit
from pm8.transfer import step

NAMES='Local Shared Nearby Recent Fast Average Cut Direct Known Zero'.split()
SIZE=24
WIDTH=64
TEST=12
STRIDE=4

def field(x,k=1):
    return np.stack([np.roll(x,-i,axis=-1) for i in range(-k,k+1)],axis=-1)

def solve(x,y):
    # Input axes are time, site, feature.
    return fit(step(0,x.swapaxes(0,1),y.T,0))

def issue(x,h):
    # The direct reader has radius 2 and a two-tick teaching delay.
    u=field(x,h)
    bank=[]
    indices=[]
    instant=[]
    rapid=[]
    for r in range(0,len(x)-1,STRIDE):
        end=max(0,r-h+1)
        start=max(0,end-WIDTH)
        instant.append(solve(u[start:end],x[start+h:end+h]))
        a=max(0,end-TEST)
        if h==1:rapid.append(solve(u[a:end],x[a+h:end+h]))
        b=max(0,(end-TEST)//WIDTH)
        if b>len(bank):
            j=(b-1)*WIDTH
            bank.append(solve(u[j:j+WIDTH],x[j+h:j+h+WIDTH]))
        if not b:
            indices.append(np.full((3 if h==1 else 1,x.shape[1]),-1,dtype=np.int16))
            continue
        lo=max(0,b-SIZE)
        w=np.stack(bank[lo:b])
        p=np.einsum('tif,bif->bti',u[a:end],w)
        loss=((p-x[a+h:end+h])**2).sum(1)
        sel=[loss.argmin(0)]
        if h==1:
            sel.extend([np.full(x.shape[1],loss.sum(1).argmin()),field(loss).sum(-1).argmin(0)])
        indices.append((np.stack(sel)+lo).astype(np.int16))
    # All blocks logged for replay. Only the last SIZE eligible blocks are accessed.
    return [np.stack(bank),np.stack(indices),np.stack(instant)],np.array(rapid)

def train(x):
    one,fast=issue(x,1)
    two,_=issue(x,2)
    return dict(zip('bank pick recent direct dpick fallback fast'.split(),one+two+[fast]))

def maps(r):
    i=np.arange(r['x'].shape[1])
    def chosen(bank,pick,default):
        return np.where(pick[...,None]<0,default[:,None],bank[pick,i])
    current=r['recent']
    selected=chosen(r['bank'],r['pick'],current)
    direct=chosen(r['direct'],r['dpick'],r['fallback'])[:,0]
    avg=current.copy()
    for j in range(len(avg)):
        b=(j*STRIDE-TEST)//WIDTH
        if b>0:avg[j]=r['bank'][max(0,b-SIZE):b].mean(0)
    return np.concatenate([selected,current[:,None],r['fast'][:,None],avg[:,None]],1),direct

def predict(r,known):
    w,d=maps(r)
    x=r['x'][:-1]
    forecasts=np.zeros((2,len(NAMES),*x.shape))
    now,later=forecasts
    # Read the same issued weights at four consecutive origins.
    for j in range(STRIDE):
        sl=slice(j,None,STRIDE)
        a=w.swapaxes(0,1)
        p=(a*field(x[sl])).sum(-1)
        now[:6,sl]=p
        now[6:8,sl]=p[0]
        later[:6,sl]=(a*field(p)).sum(-1)
        cut=field(p[3])
        cut[...,1]=p[0]
        later[6,sl]=(a[0]*cut).sum(-1)
        later[7,sl]=(d*field(x[sl],2)).sum(-1)
    now[8]=(known*field(x)).sum(-1)
    later[8]=(known*field(now[8])).sum(-1)
    return forecasts[:,:,:-1]
