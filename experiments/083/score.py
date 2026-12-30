from run import *
import json
from pm8.translate import archive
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
    issue,ends,ids=archive(r)
    rep=np.zeros((T+8,len(r['phase'])),bool)
    # The changed slot need not be the oldest.
    latest=ids.max(-1)
    h,l=np.nonzero((latest!=np.roll(latest,1,axis=0))&(latest>=24))
    rep[issue[h,l,None]+np.arange(8),l[:,None]]=True
    z['Replaced']=rep[:T-1].reshape(b[:-1].shape)
    return z
def row(s,n):
    r=read(s,n)
    a=features(r)
    p=play(r,a)
    assert np.array_equal(digest(p),r['digest'])
    assert np.array_equal(digest(a['bank']),r['map_sha'])
    ms=masks(r);g=world(r)[0].reshape(T,2*n)
    y=np.stack([r['x'][1:-1],r['x'][2:]])
    out={}
    for d in range(2):
        losses=(p[:,:,:,d]-y[:,None,:,d])**2
        t=np.arange(T-1)[:,None];loc=np.arange(n)+d*n
        active=t>=r['phase'][loc]
        j=np.maximum(0,(t-r['phase'][loc])//128)
        other=r['contacts'][j,:,loc].transpose(2,0,1)
        matched=(g[t,other]==g[t,loc])
        doc={}
        for k,v in ms.items():
            m=v[:,d]
            assert m.any()
            doc[k]=dict(count=int(m.sum()),loss=losses[:,:,m].mean(-1).tolist(),
                        contact=matched[:,m&active].mean(-1).tolist())
        def example(k,how):
            t,i=np.nonzero(ms[k][:,d])
            ok=t>=2304
            t=t[ok];i=i[ok]
            delta=losses[0,8,t,i]-losses[0,0,t,i]
            q=how(delta)
            u,j=int(t[q]),int(i[q]);l=d*n+j
            b=(u-r['phase'][l])//8;at=int(b*8+r['phase'][l])
            peer=int(other[0,u,j]);step=int((at-r['phase'][peer])//8)
            ids=a['ids'][b,l]
            assert (ids>=0).all()
            ends=r['length'][:,l].cumsum()[ids]
            return dict(t=u,i=j,peer=peer%n,at=at,source=int(step*8+r['phase'][peer]),
                        ids=ids.tolist(),ends=ends.tolist(),starts=(ends-r['length'][ids,l]).tolist(),
                        choice=r['chosen'][:,b,l].tolist(),own=a['h'][b,l].tolist(),goal=a['y'][b,l].tolist(),
                        message=a['code'][0,step,peer].tolist(),
                        input=r['x'][u,d,np.arange(j-2,j+3)%n].tolist(),
                        truth=y[:,u,d,j].tolist(),pred=p[:,:,u,d,j].tolist(),
                        incoming=p[0,:,u,d][:,np.arange(j-1,j+2)%n].tolist())
        med=lambda v:np.abs(v-np.median(v)).argmin()
        ex=[example('Replaced',how) for how in (med,np.argmax,np.argmin)]+[example('Arrival',np.argmax)]
        out[key(n,d)]=dict(rows=doc,examples=ex)
    file(s,n).write_text(json.dumps(out,allow_nan=False))
W=np.eye(12)[np.random.default_rng(883).integers(12,size=(20000,12))].mean(1)
def stat(v):
    return [v.mean(),*np.percentile(W@v,[2.5,97.5]),int(sum(v>0)),np.median(v),v.min(),SEEDS[v.argmin()]]
def tests(z):
    def win(k,m,h='One',tol=0):return bool(z[k][h][m][1]>-tol)
    v={'opportunity':win('Life','ToldLocal')}
    for m in ('Local','Fixed','Wrong','Index','Slopes','Readings','Recent','Fast'):v['Life'+m]=win('Life',m)
    v['Two']=win('Life','Local','Two')
    for h in ['One','Two']:v['Age'+h]=win('Life','Age',h,.005)
    for k in ('Replaced','LateB','LateReturn','EarlyB','EarlyReturn','Dissent'):
        v[k]=win(k,'Local',tol=0 if k in ('Replaced','LateB','LateReturn') else .02)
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
                tab[h]['ToldLocal']=stat(a[:,8]-a[:,6])
            z[w]=tab
        result[k]=z
        print(k,'misses',[t for t,v in tests(z).items() if not v])
        for w in ['Life','Replaced','Arrival','Dissent']:
            print(w,np.round(z[w]['means']['loss'][0],4),'matched',np.round(z[w]['means']['contact'],3))
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:row(*job(int(sys.argv[1])))
    else:collect()
