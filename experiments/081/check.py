from audit import *
from pathcheck import collect_paths

draws=np.random.default_rng(881).choice(12,(20000,12))
def verify(v,b):
    dist=v[draws].mean(1)
    eq(b,[np.mean(v),*np.quantile(dist,[.025,.975]),sum(v>0),np.median(v),v.min(),88100+np.argmin(v)])
def check_path(s,n,d):
    r=read(s,n,d,1)
    ms=r['modes'];e=r['edges']
    mask=np.zeros((2175,n),bool)
    for i in range(n):
        seen=set()
        for j,m in enumerate(ms[:,i]):
            side=[-1,1,-1,1][r['perm'][i,m]]
            k=(side,m,ms[j,(i+side)%n])
            if k not in seen and j>=3 and j!=9:mask[e[j]:e[j]+32,i]=True
            seen.add(k)
    assert (mask<=windows(r,1)['New']).all()
    err=(play(r,d)[1]-r['x'][2:])**2
    return int(mask.sum()),(err*mask).sum((1,2))/mask.sum()
def check_all():
    z,x,g=[json.loads((BASE/f).read_text()) for f in ['summary.json','diagnosis.json','paths.json']]
    assert len(list((BASE/'runs').glob('*.npz')))==len(list((BASE/'scores').glob('*.json')))==96
    for c in CASES:
        n,d,a=c;k=key(*c)
        for q,w in z[k].items():
            rows=[json.loads(file(s,*c).read_text())['scores'][q] for s in SEEDS]
            v=np.stack([b['mse'] for b in rows])
            eq(v,w['raw']);eq(v.mean(0),w['means'])
            assert w['count']==[b['count'] for b in rows]
            for j,name in enumerate(NAMES[1:],1):verify(v[:,1,j]-v[:,1,0],w['stats'][name])
            verify(v[:,1,9]-v[:,1,8],w['stats']['KnownZero'])
        raw=np.stack([np.load(BASE/'traces'/file(s,*c).with_suffix('.npy').name) for s in SEEDS])
        eq(raw,x[k]['raw']);eq(raw.mean(0),x[k]['mean'])
        eq(raw.mean(1)[:,:10],np.array(z[k]['New' if a else 'Early']['raw'])[:,1])
        if a:
            rows=[]
            for i,s in enumerate(SEEDS):
                r=read(s,*c);q=read(s,n,d,0)
                for tag in ('init','perm','noise','edges'):assert np.array_equal(r[tag],q[tag])
                count,cost=check_path(s,n,d)
                assert count==g[k]['count'][i]>0
                rows.append(cost)
            v=np.stack(rows)
            eq(g[k]['raw'],v);eq(g[k]['mean'],v.mean(0))
            for h,statistic in g[k]['stats'].items():verify(v[:,NAMES.index(h)]-v[:,0],statistic)
        print(k,'verified',flush=True)
if __name__=='__main__':check_all()
