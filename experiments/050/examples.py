from verify import replay
from score import *

def gather(seeds):
    slots={}
    runs=[load(s) for s in seeds]
    for seed,a in zip(seeds,runs):
        for u,case in enumerate(CASES):
            cost=a['sums'][96:,u,...,1]+a['sums'][96:,u,...,3]
            savings=cost[:,:,0]-cost[:,:,METHODS.index('Learned')]
            def at(v):
                t,i=np.unravel_index(v,savings.shape)
                return int(t)+96,int(i)
            slots[seed,case]=[(3,0),(96,12),(111,12),(160,12),(255,12),(256,12),(383,0),at(savings.argmax()),at(savings.argmin())]
    out={s:{c:[None]*9 for c in CASES} for s in seeds}
    def record(t,pred,h,last):
        for j,s in enumerate(seeds):
            a=runs[j]
            for u,c in enumerate(CASES):
                for slot,(b,i) in enumerate(slots[s,c]):
                    if b!=t:continue
                    ring=2+i//12
                    addr=ring*24+u*N+i%12
                    n=j*2+u
                    links=[i%12,*map(int,a['links'][t,addr])]
                    x=a['raw'][t,ring,u,links].astype(float)
                    y=pred[n,i]
                    np.testing.assert_allclose(y[:,Q],a['examples'][t,u,i],atol=1e-9)
                    np.testing.assert_allclose(((y-x[0,7:])**2).sum(1),a['sums'][t,u,i][:,[1,3]].sum(1),atol=1e-8)
                    out[s][c][slot]=dict(t=t,i=i%12,ring='CD'[i//12],links=links,x=x.tolist(),last=last[n,i].tolist(),
                        pred=y.tolist(),context=h[n,1:].tolist(),offset=float(a['offset'][t,u,i]),
                        beta=a['beta'][t,u,i].tolist(),group=a['membership'][t,u].tolist(),
                        choice=a['choice'][t,u,i].tolist())
    replay(seeds,record)
    return out
if __name__=='__main__':
    out={}
    for j in range(0,20,4):out.update(gather(SEEDS[j:j+4]))
    assert all(a for values in out.values() for rows in values.values() for a in rows)
    (BASE/'examples.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
