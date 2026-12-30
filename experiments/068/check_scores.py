import json
from counter import *
idx=np.random.default_rng(868).choice(16,(20000,16))
draws=np.stack([(idx==v).mean(1) for v in range(16)],axis=1)
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
def confirm(x,row):
    l,h=np.quantile(draws@x,[.025,.975])
    check([x.mean(),l,h,sum(x>0),np.median(x),min(x),SEEDS[x.argmin()]],row)
def analyze(x,rec):
    check(x,rec['raw'])
    names=dict(zip(NAMES,x.T))
    for a,data in rec['stats'].items():confirm(names[a],data)
    for name,data in rec['diff'].items():
        a,b=name.split('-');confirm(names[a]-names[b],data)
tab=json.loads((BASE/'summary.json').read_text())
more=json.loads((BASE/'contrast.json').read_text())
for p,c in JOBS:
    k=c+str(p);r=tab[k]
    assert len(r)==52
    data=[load(s,p,c) for s in SEEDS]
    a=[draw(s,p) for s in SEEDS]
    loss=np.stack([z['loss'] for z in data])
    check(np.array(r['curve']).T,[b.mean((0,1)) for b in np.split(loss,56,axis=1)])
    width=np.stack([[np.linalg.matrix_rank(b) for b in z['basis']] for z in data])
    analyze(width,r['Width'])
    for i,name in enumerate(['SpanA','SpanB']):
        scores=[]
        for z,env in zip(data,a):
            n=int(env['active'].sum()//2)
            q=env['motor'][:,n*i:n*(i+1)]
            scores.append([np.trace(q.T@b@b.T@q)/n for b in z['basis']])
        scores=np.array(scores);check(scores[:,3:6],np.ones((16,3)));scores[:,3:6]=1.0
        analyze(np.array(scores),r[name])
    for key,start,end in [('Before',1536,2080),('Joint',2080,4608),('Original',2080,2560),
                          ('Rotated',2560,3328),('Switched',3328,4096),('Restored',4096,4608),
                          ('Return',4608,5120),('Gap',2080,4608)]:
        x=loss[:,start-1536:end-1536]
        if key=='Gap':x=np.stack([v[~env['mask'][start:end].all(1)] for v,env in zip(x,a)])
        for i,metric in enumerate(METRICS):analyze(x[:,:,:,i].mean(1),r[key+metric])
    fixed=np.stack([get(s,p,c)['loss'] for s in SEEDS])
    check(fixed[:,:1024],loss[:,:1024])
    f=fixed[:,544:3072,:,2].mean(1)
    d=(fixed-loss)[:,544:3072,:,2].mean(1)
    analyze(f,more[k]['Fixed']);confirm(d[:,2]-d[:,0],more[k]['Difference'])
    print(k,'verified',flush=True)
