from precheck import *
import json
def verify(i):
    a=load(i);x,kind=world(i);n=len(x[0]);t=cut(i);ns=n//2-1
    assert a['trial'].shape==(3328,ns,2)
    assert len(a['time'])==35 and (a['examples'][8]==0).all()
    assert all(np.isfinite(r).all() for r in a.values())
    close(x[a['time']],a['input']);close(x[a['time']+1],a['target'])
    close(a['examples'][9],a['input'])
    close(a['kind'],kind)
    close(a['strength'][1],0.)
    close(a['strength'][4],0.)
    u,v=a['trial'].transpose(2,0,1)
    close(a['strength'][0],v<u)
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
    # Independent reconstruction of each bottom matrix and challenger from raw observations.
    L=n//4;W=np.zeros((L,4,9));V=W.copy();alt=W.copy()
    X=x[:-1].reshape(-1,L,4);Y=x[1:].reshape(-1,32,L,4)
    h=np.concatenate([X,np.vstack((np.zeros_like(X[:1]),X[:-1])),np.ones((len(X),L,1))],2).reshape(-1,32,L,9)
    costs=np.zeros((len(h),L,3))
    for b,r in enumerate(h):
        D=Y[b]-np.einsum('plkj,tlj->ptlk',[W,V,alt],r)
        costs[b]=np.square(D).sum((1,3)).T
        take=a['strength'][0,b,:L,None,None]
        grad=.12*np.clip(np.einsum('ptlk,tlj->plkj',D[:2],r)/32,-1,1)
        alt=W+grad[0]
        V,W=np.where(take,W,V)[a['order'][b,:L]],np.where(take,V+grad[1],alt)
    close(costs[:,:,:2],a['trial'][:,:L])
    close(costs[:,:,2],a['alternate'][:,:L])
    out={}
    for j in (1,3,5):
        end=t[j+1];sl=slice(end//32-256,end//32)
        y=x[end-8191:end];Q=frames(i,j)[1]
        cost=a['loss'][:,sl].sum(1)/8191
        target=a['axes'][:,sl].sum((1,2))/16382
        close(np.square(y).sum()/8191,cost[8])
        close(np.square(y@Q.T).mean(),target[8])
        out[VISITS[j]+' late']={'net':cost[8]-cost,'target':target,'other':cost-2*target}
    raw=a['raw'][:,1:].sum(2).reshape(12,3,L,4)
    by={}
    for k,name in enumerate(DOMAINS+['Bits','All']):
        mask=kind[1:]==k if k<3 else (kind[1:]<2 if k==3 else kind[1:]>=0)
        for limit,prefix in [(L,'diff '),(4,'common ')]:
            cost=np.array([raw[:,b,:limit][:,mask[b,:limit]].mean((1,2)) for b in range(3)]).mean(0)/2047
            by[prefix+name]=cost-cost[0]
    # Alternative, scalar walk of lineage and last use.
    a0=list(range(L));g=list(range(L,2*L));hist={};count=0
    hit=np.zeros(6);gain=np.zeros(6)
    for b,pair in enumerate(a['order'][:,:L]):
        j=np.searchsorted(t[1:]//32,b,side='right');moves=a['strength'][0,b,:L]
        if j>=2 and j%2==0 and b<t[j+1]//32-2:count+=L
        for site in range(L):
            d=kind[j//2,site] if j%2==0 else 3
            if moves[site]:
                a0[site],g[site]=g[site],a0[site]
                if j>=2 and j%2==0 and b<t[j+1]//32-2:
                    prev,loc,fmt=hist.get(a0[site],(-1,-1,3))
                    cat=3 if loc<0 else 2 if loc==site else 0 if fmt!=3 and (fmt==2)==(d==2) else 1
                    for z in [cat,5]+([4] if cat==0 and prev<t[j]//32 else []):
                        hit[z]+=1;gain[z]+=costs[b+1,site,2]-costs[b+1,site,0]
            hist[a0[site]]=(b,site,d)
        g=[g[u] for u in pair]
        assert len(set(a0+g))==2*L
    by['promote']=hit/count;by['saving']=gain/(128*count)
    out['Returns whole']=by
    return out
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(928).choice(12,(20000,12))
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
