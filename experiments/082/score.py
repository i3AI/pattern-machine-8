from run import *
import json
from pm8.echo import normal,evidence
CASES=[(n,d) for n in (16,64) for d in range(2)]
def key(n,d):return DOM[d]+str(n)
def file(s,n):return BASE/'scores'/f'{s}-{n}.json'
def masks(r):
    g,b,m,l=world(r)
    t=np.arange(T-1)
    spans={'Life':(0,T),'A':(0,4096),'B':(4096,8192),'Return':(8192,T),
           'EarlyB':(4096,4608),'LateB':(6144,8192),'EarlyReturn':(8192,8704),'LateReturn':(10240,T)}
    z={k:np.broadcast_to(((t>=i)&(t<j))[:,None,None],b[:-1].shape) for k,(i,j) in spans.items()}
    arr=np.zeros_like(m)
    arr[1:]=(b[1:]!=b[:-1])&~(m[1:]|m[:-1])&(r['lag']==16)
    arr[[4096,8192]]=False
    early=np.logical_or.reduce([np.roll(arr,j,axis=0) for j in range(8)])
    early[:7]=np.maximum.accumulate(arr[:7],axis=0)
    z.update(Dissent=m[:-1],Quiet=~m[:-1],Arrival=arr[:-1],Early=(early&~m)[:-1])
    return z
def contacts(r):
    # Contact uses the affiliation at prediction time.
    g=world(r)[0].reshape(T,-1)
    ids=r['contacts'].repeat(128,axis=0)
    match=g[np.arange(T)[:,None,None],ids]==g[:,None]
    leading=r['lag'].ravel()[ids]==0
    return np.stack([v.reshape(T,3,2,-1)[:-1] for v in (match,leading,match&leading)])
def row(s,n):
    r=read(s,n);p=play(r)
    assert np.array_equal(r['digest'],digest(p))
    y=np.stack([r['x'][1:-1],r['x'][2:]])
    losses=(p-y[:,None])**2
    c=contacts(r).swapaxes(1,2);ms=masks(r)
    out={}
    _,(idx,valid,own,*_)=evidence(r['x'])
    h=normal(own)
    for d in range(2):
        doc={}
        for k,a in ms.items():
            m=a[:,d]
            assert m.any()
            doc[k]=dict(count=int(m.sum()),loss=losses[:,:,:,d][:,:,m].mean(-1).tolist(),
                        contact=c[:,:,:,d][:,:,m].mean(-1).tolist())
        def example(k,how):
            t,i=np.nonzero(ms[k][:,d])
            ok=t>=2048
            t=t[ok];i=i[ok]
            diff=losses[0,8,t,d,i]-losses[0,0,t,d,i]
            q=how(diff)
            u,j=int(t[q]),int(i[q]);b=u//8;l=d*n+j
            other=r['contacts'][b//16,:,l]
            a=h[b,l];v=h[b,other[0]]
            w=r['slow'][0,b,l]
            z=w[0]*a+w[1]*v if w.any() else a
            return dict(t=u,i=j,peer=(other%n).tolist(),weights=w.tolist(),
                        reports=np.stack([a,v,z]).tolist(),start=int(idx[b,0]),
                        chosen=r['chosen'][:,b,l].tolist(),
                        input=r['x'][u,d,np.arange(j-2,j+3)%n].tolist(),
                        truth=y[:,u,d,j].tolist(),pred=p[:,:,u,d,j].tolist(),
                        incoming=p[0,:,u,d][:,np.arange(j-1,j+2)%n].tolist())
        med=lambda v:np.abs(v-np.median(v)).argmin()
        ex=[example('Arrival',how) for how in (med,np.argmax,np.argmin)]+[example('Dissent',np.argmin)]
        out[key(n,d)]=dict(rows=doc,examples=ex)
    file(s,n).write_text(json.dumps(out,allow_nan=False))
W=np.eye(12)[np.random.default_rng(882).integers(12,size=(20000,12))].mean(1)
def stat(v):
    return [v.mean(),*np.percentile(W@v,[2.5,97.5]),int(sum(v>0)),np.median(v),v.min(),SEEDS[v.argmin()]]
def tests(z):
    def win(k,m,h='One',tol=0):return bool(z[k][h][m][1]>-tol)
    v={'opportunity':win('Arrival','ToldLocal')}
    for m in ('Local','Shift','Raw','Error'):v['Arrival'+m]=win('Arrival',m)
    for m in ('Local','Fast','Equal','Plain'):v['Life'+m]=win('Life',m)
    v['Two']=win('Life','Local','Two')
    v['Peer']=win('Dissent','Peer')
    for k in ('LateB','LateReturn','EarlyB','EarlyReturn','Dissent'):
        v[k]=win(k,'Local',tol=0 if k.startswith('Late') else .02)
    return v
def collect():
    result={}
    for n,d in CASES:
        k=key(n,d)
        records=[json.loads(file(s,n).read_text())[k]['rows'] for s in SEEDS]
        z={}
        for w in records[0]:
            raw={q:np.array([v[w][q] for v in records]) for q in ('count','loss','contact')}
            tab=dict(raw={q:v.tolist() for q,v in raw.items()},means={q:v.mean(0).tolist() for q,v in raw.items()})
            for j,h in enumerate(['One','Two']):
                a=raw['loss'][:,j]
                tab[h]={m:stat(a[:,i]-a[:,0]) for i,m in enumerate(METHODS) if i}
                tab[h]['ToldLocal']=stat(a[:,8]-a[:,7])
            z[w]=tab
        result[k]=z
        print(k,'misses',[t for t,v in tests(z).items() if not v])
        for w in ['Life','Arrival','Dissent']:
            print(w,np.round(z[w]['means']['loss'][0],4),'matched',np.round(z[w]['means']['contact'][0],3))
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:row(*job(int(sys.argv[1])))
    else:collect()
