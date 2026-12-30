"""Learn a forecast of which private map will predict better."""
import numpy as np
from pm8.contact import fit
from pm8.glimpse import digest
NAMES='Joint Read Local Solo Raw Late Shared Pool Told MatchRead MatchLocal'.split()
M=len(NAMES)
def live(n,blocks,explore,draw,known,sample):
    S=len(known);K=S*M
    sq=np.zeros((K,n,2,6,2));prod=np.zeros_like(sq)
    g=np.zeros((K,n,n+1,n+1))
    m=np.arange(K)%M;k=np.arange(K)//M
    prev=np.zeros((K,n));raw=prev.copy()
    old=np.zeros((33,K,n));site=np.arange(n);row=np.arange(K)[:,None]
    tick=np.arange(16);u=np.arange(4)
    slots=np.arange(2)
    out={};trace=[]
    def put(key,v):
        if key not in out:
            out[key]=np.empty((blocks,S,M,*v.shape[1:]),dtype='b' if key in ['choice','write','read'] else 'f')
        out[key][b]=v.reshape(S,M,*v.shape[1:])
    for b in range(blocks):
        w=prod/(1+sq)
        x=np.broadcast_to(prev[:,None,:],(K,n,n)).copy()
        diag=np.eye(n)
        x[np.isin(m,[2,3,10])]*=diag
        x[m==4]=raw[m==4,None,:]
        x[m==5]=prev[m==5,None,:]*diag+old[(b-33)%33,m==5,None,:]*(1-diag)
        p=(fit(g)*x).sum(-1)
        p[m==6]=prev[m==6].mean(1,keepdims=True)
        p[(m==7)|(m==8)]=0
        read=(p>0).astype('b')
        read[m==8]=known[:,b]
        a=w[row,site,read]
        pick=(a*a).sum(-1).argmax(-1)
        j=np.where(explore[k,b],draw[k,b],pick[:,:,None])
        j[m==9]=j[m==0];j[m==10]=j[m==0]
        value,i,h,target=sample(b,k,j)
        pred=a[row[:,:,None],site[:,None],j]*value[...,None]
        pred=pred.clip(-1,1)
        selected=j[row[:,:,None],site[:,None],i]
        reading=value[row[:,:,None],site[:,None],i]
        both=w[row[:,:,None,None],site[:,None,None],slots[:,None],selected[:,:,None,:],h[:,:,None,:]]
        loss=((both*reading[:,:,None,:]).clip(-1,1)-target[:,:,None,:])**2
        d=loss[:,:,0].mean(-1)-loss[:,:,1].mean(-1)
        raw=(reading*target).mean(-1)
        write=(p+d>0).astype('b')
        for z in [1,3,9]:write[m==z]=d[m==z]>0
        write[m==6]=p[m==6]+d[m==6].mean(-1,keepdims=True)>0
        write[m==7]=0;write[m==8]=known[:,b]
        for name,v in [('choice',j),('prediction',pred),('p',p),('d',d),('write',write),('read',read),('raw',raw)]:put(name,v)
        state=np.concatenate([x,d[...,None]],2)
        g*=.995;g+=state[:,:,:,None]*state[:,:,None,:]
        for t in u:
            ids=(row,site,write,selected[:,:,t],h[:,:,t])
            sq[ids]+=reading[:,:,t]**2
            prod[ids]+=reading[:,:,t]*target[:,:,t]
        old[b%33]=d
        prev=d
        trace.append(digest(g,sq,prod,prev,raw))
    out['trace']=np.array(trace,dtype='V32')
    return out
