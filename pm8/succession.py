"""Compact messages for two overlapping local observation banks."""
import numpy as np
from pm8.message import Projection,whiten


def align(values,target):
    u,_,v=np.linalg.svd(values.T@target,full_matrices=False)
    return u@v


def initial(basis):
    # Bridge, Copy, RandomCode. Last row is a bias.
    return np.repeat(np.pad(basis,((0,0),(0,1),(0,0)))[None],3,axis=0)


def centered(x,p):
    return np.vstack([p,-x.mean(0)@p])


def prepare(x,y,basis,current,first,retire):
    """Map the next pair from a completed overlap. Keep no raw samples across blocks."""
    width=current.shape[-1]
    xx=x-x.mean(0)
    yy=y-y.mean(0)
    out=current.copy()
    for k in (0,2):
        if k==0:
            p=Projection(x).fit(y,width=width)[1]
            q=Projection(y).fit(x,width=width)[1]
        else:
            p,q=[b@whiten(v@b) for v,b in zip((xx,yy),basis[:2])]
        p=p@align(xx@p,xx@current[k,0,:-1])
        q=q@align(yy@q,xx@p)
        out[k]=[centered(x,p),centered(y,q)]
    # Distill what was actually broadcast in this block.
    teacher=xx@current[1,0,:-1]
    copy=np.linalg.solve(yy.T@yy+len(y)*.001*np.eye(yy.shape[1]),yy.T@teacher)
    out[1,1]=centered(y,copy)
    if first:out[1,0]=out[0,0]
    if retire:
        out[:,0]=out[:,1]
        out[:,1]=np.pad(basis[2],((0,1),(0,0)))
    return out
