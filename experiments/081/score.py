from run import *
import json
from pm8.mosaic import maps,field
W=np.eye(12)[np.random.default_rng(881).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(W@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def key(n,d,a):return DOM[d]+str(n)+SCHED[a]
def windows(r,a):
    t=np.arange(T-1)
    e=r['edges']
    j=np.searchsorted(e,t,side='right')-1
    visit=field(r['modes'])
    novel=np.array([~(visit[:i]==v).all(-1).any(0) for i,v in enumerate(visit)])
    short=(j>=3)&(j!=9)
    start=t-e[j];remaining=e[j+1]-t
    early=short&(start<32)
    m=dict(Life=t>=0,Early=early,First=early&(start==0),Late=short&(remaining<=32),
           D=j==9,Learned=(j==9)&(remaining<=64),Before=early&(j<9),After=early&(j>9))
    out={k:np.broadcast_to(b[:,None],r['x'][:-2].shape) for k,b in m.items()}
    if a:out['New']=early[:,None]&novel[j]
    return out
def row(s,n,d,a):
    r=read(s,n,d,a);p=play(r,d)
    assert np.array_equal(digest(p),r['digest'])
    y=np.stack([r['x'][1:-1],r['x'][2:]])
    err=(p-y[:,None])**2
    ms=windows(r,a)
    scores={}
    for k,m in ms.items():
        assert m.any()
        scores[k]=dict(count=int(m.sum()),mse=err[:,:,m].mean(-1).tolist())
    h=ms['New' if a else 'Early']
    t,i=np.nonzero(h)
    delta=err[1,1,t,i]-err[1,0,t,i]
    w,direct=maps(r)
    def example(q):
        u,v=int(t[q]),int(i[q]);b=u//4
        idx=np.arange(v-1,v+2)%n
        return dict(t=u,i=v,x=r['x'][u,(np.arange(v-2,v+3)%n)].tolist(),
            truth=y[:,u,v].tolist(),pred=p[:,:,u,v].tolist(),
            peers=p[0,:,u][:,idx].tolist(),weights=w[b,0,idx].tolist(),
            choice=r['pick'][b][:,idx].tolist(),direct=int(r['dpick'][b,0,v]),
            modes=r['modes'][np.searchsorted(r['edges'],u,side='right')-1,idx].tolist())
    examples=[example(q) for q in [0,delta.argmax(),delta.argmin(),np.abs(delta-np.median(delta)).argmin()]]
    return dict(scores=scores,examples=examples)
def summary(rows):
    z={}
    for k in rows[0]['scores']:
        v=[r['scores'][k] for r in rows]
        a=np.array([r['mse'] for r in v])
        stats={m:stat(a[:,1,j]-a[:,1,0]) for j,m in enumerate(NAMES[1:],1)}
        stats['KnownZero']=stat(a[:,1,9]-a[:,1,8])
        z[k]=dict(raw=a.tolist(),means=a.mean(0).tolist(),count=[r['count'] for r in v],stats=stats)
    return z
def tests(z):
    def pos(k,m):return bool(z[k]['stats'][m][1]>0)
    v={'opportunity':pos('Life','KnownZero'),'acquisition':pos('Learned','Zero'),
       'cost':bool(z['Life']['stats']['Recent'][1]>-.02)}
    if 'New' in z:
        v['knownNew']=pos('New','KnownZero')
        v.update({'New'+m:pos('New',m) for m in ['Shared','Recent','Fast','Average','Cut','Direct','Nearby']})
        v.update({'Life'+m:pos('Life',m) for m in ['Shared','Recent']})
        v['scope']=pos('Early','Shared')
    else:
        v['sharedCost']=bool(z['Life']['stats']['Shared'][1]>-.02)
        v['scope']=bool(z['Early']['stats']['Shared'][2]<0)
    return v
def file(*args):return BASE/'scores'/(path(*args).stem+'.json')
def collect():
    result={}
    for c in CASES:
        z=summary([json.loads(file(s,*c).read_text()) for s in SEEDS])
        result[key(*c)]=z
        print(key(*c),[k for k,v in tests(z).items() if not v])
        for k in ['Life','Early','First','Learned']+(['New'] if c[2] else []):
            print(k,np.round(z[k]['means'][1],4))
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]))
        file(*args).write_text(json.dumps(row(*args),allow_nan=False))
    else:collect()
