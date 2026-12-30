from pathlib import Path
import numpy as np
import sys,importlib,hashlib
from pm8.transfer import assign,simulate
from pm8.ongoing import segments,statistics,prefix,encode,summarize
base=importlib.import_module('experiments.077.run')
BASE=Path(__file__).resolve().parent
N=6144;B=64;T=N*12;SEEDS=range(87800,87812)
NAMES='Direct Centers Fixed Given DOnly COnly Recent Local DDelay CDelay DOld COld'.split()
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def world(s,k,d):
    a=base.draw(s,k,d);r=np.random.default_rng([78,s,k]);F=k*3//4
    L=len(a['end']);fam=r.integers(F,size=L)
    p=unit(r.normal(size=(F,6)))[fam]
    v=r.normal(size=(L,6))
    a['motor']=np.stack([p,unit(v-p*(v*p).sum(1)[:,None])],1)
    a['family']=fam
    a['trait']=np.stack([r.normal(size=(F,8))[fam],r.normal(size=(L,8))])
    return a
def prepare(s,k,d):
    a=world(s,k,d);u,wo,y,fc,ww,cw=base.experience(a)
    h=statistics(u[None],y[None])
    cuts=segments(h,y[None])
    tab=summarize(h[0],prefix(a['payload'][None])[0],fc,cuts)
    time=12*np.arange(1,N+1);q=encode(h[0],np.maximum(time-16,0),time)
    ids=np.searchsorted(cuts,time-20,'right')[:,None]-np.arange(k-1,-1,-1)
    slots=np.where((ids>0)&(tab[ids.clip(min=0),1]>=time[:,None]-104*k),ids,0)
    score=(tab[slots,2:38]*q[:,None]).sum(-1)
    win=slots[np.arange(N),score.argmax(1)]*(score.max(1)>=.65)
    sim=score.max(1)*(win>0);mem=tab[win,38:46]
    obj=a['ids'][a['cur']];family=a['family'][obj]
    c=assign(q);labels=np.stack([c,assign(q,False),family,c],1)
    target=a['target'][None]+a['trait'][:,obj]
    pay=(target[:,:,None]*a['opts']).sum(-1)
    digest=hashlib.sha256()
    for x in (u,wo,y,a['payload'],tab,q,a['cue'],a['opts'],target):digest.update(x.tobytes())
    logs=dict(ww=ww,cw=cw,cur=a['cur'],obj=obj,ends=a['end'],family=family,visit=a['visit'][a['cur']],
              work=((wo-1)**2).reshape(N,12).sum(1),energy=(u*u).reshape(N,-1).sum(1),
              cuts=cuts,win=win,sim=sim,mem=mem,labels=labels,pay=pay,digest=np.frombuffer(digest.digest(),np.uint8))
    return a,q,logs
def run(s,k,d):
    a,q,r=prepare(s,k,d)
    data=[simulate(q,r['labels'],a['cue'],r['mem'],r['sim'],a['opts'],p) for p in r['pay']]
    for key in data[0]:r[key]=np.stack([z[key] for z in data])
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
