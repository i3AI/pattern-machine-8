from run import *
import json
z=json.loads((BASE/'summary.json').read_text())
idx=np.random.default_rng(865).choice(16,(20000,16))
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
def confirm(x,r):
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
    check([x.mean(),lo,hi,(x>0).sum(),np.median(x),min(x),86500+x.argmin()],r)
for i in range(4):
    d,c=jobs(i)
    tab=z[c+str(d)]
    rows=[load(s,d,c) for s in SEEDS]
    samples={}
    def add(k,v):samples.setdefault(k,[]).append(v)
    loss=np.stack([r['loss'] for r in rows])
    check(np.array(tab['curve']).T,[x.mean((0,1)) for x in np.split(loss,36,1)])
    for a,r in enumerate(rows):
        for key,l,h in [('Before',1024,1536),('Hidden',1536,4096),('Late',3584,4096),('Early',4096,4224),('Return',4096,4608)]:
            for b,name in enumerate(['Error','Cost']):
                add(key+name,r['loss'][l:h,:,b].mean(0))
        t=r['fork']
        assert tab['count'][a]==len(t) and tab['actualSensor'][a]==sum(r['sensor'][t])
        delta=r['target'][:,1]-r['target'][:,0]
        seen=r['branches'][:,1]-r['branches'][:,0]
        change=np.mean((seen-delta[:,None])**2,axis=(0,2))
        add('Response',np.mean(seen**2,axis=(0,2)))
        add('Contrast',1-change/np.mean(delta**2))
        hit=np.zeros((len(t),K))
        for b,j in enumerate(t):
            hit[b,:5]=np.isin(r['pick'][j,:5],r['pair'][j])
        hit[:,6]=1
        add('Hit',hit.mean(0))
        results=[]
        for j,lab in enumerate(['Sensor','World','Mirror']):
            y=r['target'][:,j%2,None,:]
            err=((r['branches'][:,min(j,1)]-y)**2).mean((0,2))
            cost=((r['act'][:,min(j,1)]*.8+y-r['goal'][t,None])**2).mean((0,2))
            add(lab,cost)
            if j<2:
                add(lab+'Error',err)
                results.append((cost,err))
        add('Paired',np.mean(results,axis=0)[0]);add('PairError',np.mean(results,axis=0)[1])
    assert samples.keys()==tab.keys()-{'curve','count','actualSensor'}
    for key,vs in samples.items():
        rec=tab[key]
        check(np.array(vs),rec['raw'])
        raw=dict(zip(NAMES,np.array(vs).T))
        for name,v in raw.items():
            check(v.mean(),rec['mean'][name]);confirm(v,rec['stats'][name])
        for pair,v in rec['diff'].items():
            x,y=pair.split('-')
            confirm(raw[x]-raw[y],v)
    print(c,d,'statistics verified')
