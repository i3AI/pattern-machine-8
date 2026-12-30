from precheck import *
import json
def verify(i):
    a=load(i);x,kind=world(i);n=len(x[0]);t=cut(i);ns=n//2-1
    assert a['offers'].shape==(3328,ns,4,9)
    assert len(a['time'])==35 and (a['examples'][8]==0).all()
    assert all(np.isfinite(r).all() for r in a.values())
    close(x[a['time']],a['input']);close(x[a['time']+1],a['target'])
    close(a['examples'][9],a['input'])
    close(a['kind'],kind)
    close(a['strength'][1],0.)
    close(a['strength'][2,:,:-1],.25);close(a['strength'][3,:,:-1],.5)
    close(a['strength'][6,:,n//4:],0.)
    close(a['strength'][:,:,-1],0.)
    u,v=a['trial'].transpose(2,0,1)
    close(np.maximum(0,np.minimum(.5,u/np.where(v>0,v,1))),a['strength'][0])
    assert (a['offers'][0]==0).all()
    for k,l in enumerate(a['time']):
        T=a['sampleT'][k];A,H=operators(T,n)
        total=np.zeros(n)
        for j,(s,h) in enumerate(zip(layers(n),H)):
            total+=h@a['terms'][k,s].ravel()
            if j==0:close(total,a['examples'][7,k])
        close(total,a['examples'][0,k])
    for j in range(0,7,2):
        sl=slice(t[j]//32,t[j+1]//32)
        close(a['raw'][:,j//2].sum(2),a['loss'][:,sl])
        close((x[t[j]+1:t[j+1]]**2).sum(0),a['raw'][8,j//2].sum(0))
        close((np.diff(x[t[j]:t[j+1]],axis=0)**2).sum(0),a['raw'][9,j//2].sum(0))
    # Independent first-level updates from the offer ledger throughout the lifetime.
    L=n//4;W=a['offers'][:,:L];idx=a['order'][:,:L]
    blocks=np.arange(len(idx))[:,None]
    X=x[:-1].reshape(-1,L,4);Y=x[1:].reshape(-1,L,4)
    prev=np.zeros_like(X);prev[1:]=X[:-1]
    h=np.concatenate([X,prev,np.ones((len(X),L,1))],2).reshape(-1,32,L,9)
    pred=np.einsum('btlj,blkj->btlk',h,W)
    err=Y.reshape(pred.shape)-pred
    d=W[blocks,idx]-W
    diff=np.einsum('btlj,blkj->btlk',h,d)
    close((diff*err).sum((1,3)),u[:,:L])
    close((diff*diff).sum((1,3)),v[:,:L])
    new=W+.12*np.clip(np.einsum('btlk,btlj->blkj',err,h)/32,-1,1)+d*a['strength'][0,:,:L,None,None]
    close(new[:-1],W[1:])
    out={}
    for j in (1,3,5):
        end=t[j+1];sl=slice(end//32-256,end//32)
        y=x[end-8191:end];Q=frames(i,j)[1]
        cost=a['loss'][:,sl].sum(1)/8191
        target=a['axes'][:,sl].sum((1,2))/16382
        close(np.square(y).sum()/8191,cost[8])
        close(np.square(y@Q.T).mean(),target[8])
        out[VISITS[j]+' late']={'net':cost[8]-cost,'target':target,'other':cost-2*target}
    raw=a['raw'][:,1:].sum((1,2)).reshape(12,L,4)
    blocks=np.concatenate([np.arange(t[j]//32,t[j+1]//32) for j in (2,4,6)])
    by={}
    for k,name in enumerate(DOMAINS+['All']):
        mask=kind==k if k<3 else np.ones(L,bool)
        for limit,prefix in [(L,'diff '),(4,'common ')]:
            cols=np.flatnonzero(mask[:limit])
            cost=raw[:,cols].mean((1,2))/(3*2047)
            by[prefix+name]=cost-cost[0]
        same=[];other=[]
        for b in blocks:
            for j in np.flatnonzero(mask):
                dest=same if (kind[j]==2)==(kind[idx[b,j]]==2) else other
                dest.append(a['strength'][0,b,j])
        by['accept '+name]=[np.mean(same),np.mean(other),np.mean(same)-np.mean(other)]
    out['Returns whole']=by
    return out
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(927).choice(12,(20000,12))
    for s,n in enumerate(WIDTHS+['growth']):
        if s<3:
            rows=[verify(i) for i in range(s,36,3)]
            if s==0:small=rows
        else:
            rows=[{w:{k:np.subtract(d[k],a[w][k]) for k in d} for w,d in b.items()} for a,b in zip(small,rows)]
        for w,d in rows[0].items():
            for k in d:
                for m,b in enumerate(np.array([r[w][k] for r in rows]).T):
                    ref=z[str(n)][w][k][m]
                    close(b,ref['values'])
                    close(np.quantile(b[ids].mean(1),[.025,.975]),[ref['lo'],ref['hi']])
                    close([b.mean(),np.median(b),b.min()],[ref['mean'],ref['median'],ref['worst']])
                    assert int(sum(b>0))==ref['wins']
        print(n,'transfers, samples, domains, selection, intervals and projections verified',flush=True)
if __name__=='__main__':main()
