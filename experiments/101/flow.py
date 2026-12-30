"""Exploratory flow accounting. Diagnostic classification only, no new learning."""
from score import *
def flow(i):
    n=cfg(i)[1];e=cuts(n);k=n//2;idx=np.delete(np.arange(0,k,2),1)
    schedule=world(i)[2];s=load(i)
    pair=np.empty_like(schedule)
    np.put_along_axis(pair,schedule,schedule[:,np.arange(k)^1],axis=1)
    # Only transitions within a single visit.
    controlled=np.concatenate([np.arange(e[j],e[j+1]-1) for j in (0,2,4)])
    horizon=np.concatenate([np.arange(e[j],e[j+1]-32) for j in (0,2,4)])
    truth=s['ports'][8][:,idx]
    p=abs(s['ports'][:5].astype(int))
    current=p[:,:,idx]==truth
    after=np.roll(p,-1,axis=1)[:,:,idx]
    offered=np.take_along_axis(p,pair[None,:,idx],axis=2)
    match=offered==truth
    assert not (match&current).any()
    switched=after!=p[:,:,idx]
    np.testing.assert_array_equal(after[:,:-1],np.where(switched,offered,p[:,:,idx])[:,:-1])
    def count(mask):return mask[:,controlled].sum((1,2))
    got=switched&match
    # Measure post-entry residence. Only new admissions with 32 more blocks available.
    survive=got[:,horizon].copy()
    for t in range(1,33):survive &= current[:,horizon+t]
    rates=np.stack([count(match),count(got),count(~(match|current)),count(switched&~(match|current)),
        count(current),count(current&switched),got[:,horizon].sum((1,2)),survive.sum((1,2))],1)
    s0=s['stats'][0,:-1,3]>0
    active=controlled[s0[controlled]]
    err=s['stats'][0,active+1,4]/(64*n)
    return rates,[len(active),int(sum(err<0)),err.mean()]
def make():
    z={}
    for j,n in enumerate([16,48]):
        paired=[flow(k*2+j) for k in range(12)]
        x=np.stack([v[0] for v in paired])
        rates=x[:,:,1::2]/np.maximum(x[:,:,::2],1)
        assert x[:,:,:6:2].min()>0
        # No seed-level survival fraction when no new admission is available.
        a=z[str(n)]=dict(counts=x.tolist(),total=x.sum(0).tolist(),by_seed=[list(map(stat,u.T)) for u in rates.transpose(1,0,2)[:,:,:3]],
            select=[stat(rates[:,m,0]-rates[:,m,1]) for m in range(5)],
            protect=[stat(rates[:,m,1]-rates[:,m,2]) for m in range(5)],
            future=np.array([v[1] for v in paired]).tolist())
        for m,b in enumerate(x.sum(0)):
            print(n,NAMES[m],b,np.round(b[1::2]/b[::2],5),fmt(a['select'][m]),fmt(a['protect'][m]))
        print('future',np.sum(a['future'],0),np.mean(a['future'],0))
    (BASE/'flow.json').write_text(json.dumps(z,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':make()
