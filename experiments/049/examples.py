from verify import replay
from score import *

def gather(seeds):
    slots={}
    for j,seed in enumerate(seeds):
        a=load(seed)
        for u,case in enumerate(CASES):
            z=slice(N*u,N*(u+1))
            cost=a['sums'][304:,z,...,1]+a['sums'][304:,z,...,3]
            savings=cost[:,:,0]-cost[:,:,4]
            def at(v):
                t,i=np.unravel_index(v,savings.shape)
                return int(t)+304,int(i)
            slots[seed,case]=[(160,0),(175,0),(255,0),(256,0),(304,0),(383,0),at(savings.argmax()),at(savings.argmin())]
    out={s:{c:[None]*8 for c in CASES} for s in seeds}
    runs=[load(s) for s in seeds]
    def record(t,pred,contexts,last):
        for j,s in enumerate(seeds):
            a=runs[j]
            for u,c in enumerate(CASES):
                for slot,(b,i) in enumerate(slots[s,c]):
                    if b!=t:continue
                    addr=u*N+i
                    n=j*24+addr
                    links=[i,*map(int,a['links'][t,addr])]
                    x=a['raw'][t,0,u,links].astype(float)
                    y=pred[n]
                    np.testing.assert_allclose(y[:,Q],a['examples'][t,addr],atol=1e-9)
                    np.testing.assert_allclose(((y-x[0,7:])**2).sum(1),a['sums'][t,addr][:,[1,3]].sum(1),atol=1e-8)
                    out[s][c][slot]=dict(t=t,i=i,links=links,x=x.tolist(),last=last[n].tolist(),
                        pred=y.tolist(),context={k:v[n,1:].tolist() for k,v in contexts.items()},
                        offset=a['offset'][t,addr].tolist(),beta=a['beta'][t,addr].tolist(),
                        trust=float(a['trust'][t,addr]),driver=float(a['driver'][t,0]))
    replay(seeds,record)
    return out


if __name__=='__main__':
    out={}
    for j in range(0,20,4):out.update(gather(SEEDS[j:j+4]))
    assert all(a for values in out.values() for rows in values.values() for a in rows)
    (BASE/'examples.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
