from verify import replay
from score import *

def gather(seeds):
    slots={}
    runs=[load(s) for s in seeds]
    for seed,a in zip(seeds,runs):
        for u,case in enumerate(CASES):
            cost=a['sums'][256:,0,u,12:,...,1]+a['sums'][256:,0,u,12:,...,3]
            savings=cost[:,:,0]-cost[:,:,METHODS.index('Support')]
            def at(v):
                t,i=np.unravel_index(v,savings.shape)
                return 0,int(t)+256,int(i)+12
            slots[seed,case]=[(0,159,12),(0,255,12),(0,256,12),(0,271,12),(0,383,12),
                              (1,256,12),(1,271,12),(1,383,12),(0,271,0),at(savings.argmax()),at(savings.argmin())]
    out={s:{c:[None]*11 for c in CASES} for s in seeds}
    def record(t,pred,h,last):
        for j,s in enumerate(seeds):
            a=runs[j]
            for u,c in enumerate(CASES):
                for slot,(path,b,i) in enumerate(slots[s,c]):
                    if b!=t:continue
                    ring=i//12
                    addr=ring*24+u*N+i%12
                    n=j*4+path*2+u
                    links=[i%12,*map(int,a['links'][t,path,addr])]
                    x=a['raw'][t,path,ring,u,links].astype(float)
                    y=pred[n,i]
                    np.testing.assert_allclose(y[:,Q],a['examples'][t,path,u,i],atol=1e-9)
                    np.testing.assert_allclose(((y-x[0,7:])**2).sum(1),a['sums'][t,path,u,i][:,[1,3]].sum(1),atol=1e-8)
                    end=8 if t<256 else 11
                    out[s][c][slot]=dict(t=t,i=i%12,ring='AB'[ring],path=PATHS[path] if t>=256 else 'Both',
                        links=links,x=x.tolist(),last=last[n,i].tolist(),pred=y[:end].tolist(),
                        context=h[n,1:].tolist(),offset=float(a['offset'][t,path,u,i]),
                        beta=a['beta'][t,path,u,i,:end-1].tolist(),group=a['choice'][t,path,u,:,:end-4].T.tolist(),
                        choice=a['choice'][t,path,u,i,:end-4].tolist())
    replay(seeds,record)
    return out
if __name__=='__main__':
    out={}
    for j in range(0,20,4):out.update(gather(SEEDS[j:j+4]))
    assert all(a for values in out.values() for rows in values.values() for a in rows)
    (BASE/'examples.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
