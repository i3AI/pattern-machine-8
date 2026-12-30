from run import *
import json
cases={text+str(n):(n,d) for n in (12,48) for d,text in enumerate(DOM)}
spans=dict(Life=(0,N-1),Start=(0,L),Away=(L,2*L),Return=(2*L,N-1),
           EarlyAway=(L,L+128),EarlyReturn=(2*L,2*L+128),LateReturn=(N-2048,N-1))
W=np.eye(12)[np.random.default_rng(880).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(W@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def masks(y,c,p):
    t=np.arange(N)
    out={k:np.broadcast_to((t>=a)&(t<b),y.shape) for k,(a,b) in spans.items()}
    for k in ['Start','Away','Return']:
        for label,r in [('Conflict',c),('Surprise',p)]:
            out[k+label]=out[k]&(y!=0)&((y>=0)!=(r>=0))
    return out
def row(s,n,d):
    r=read(s,n,d);y,c,z,e=inputs(r,d)
    pred,p,iso,dig,idig=play(r,d)
    for key,v in [('digest',dig),('idigest',idig),('bits',np.packbits(pred>=0,axis=-1)),
                  ('isolated',np.packbits(iso>=0,axis=-1)),('context',np.packbits(p>=0,axis=-1))]:
        assert np.array_equal(v,r[key])
    groups=masks(y,c,p)
    out={}
    for key,m in groups.items():
        i,t=np.nonzero(m);assert len(t)>0
        target=np.stack((y[i,t],y[i,t+1]))
        values=pred[:,:10 if t.min()<L else 11,i,t]
        names=METHODS[:values.shape[1]]
        if t.min()>=2*L:
            values=np.concatenate([values,iso[:,None,i,t-L]],1);names=names+['Isolated']
        regret=np.maximum(0,np.where(values>=0,-target[:,None],target[:,None])).mean(-1)
        out[key]=dict(count=len(t),names=names,regret=regret.tolist(),mse=((values-target[:,None])**2).mean(-1).tolist())
    return out
def summarize(rows):
    out={}
    for key in rows[0]:
        names=rows[0][key]['names']
        raw={k:np.array([v[key][k] for v in rows]) for k in ['count','regret','mse']}
        a=raw['regret']
        pairs=[(0,j) for j in range(1,len(names))]+[(8,1)]
        if len(names)>10:pairs.append((10,1))
        out[key]=dict(names=names,raw={k:v.tolist() for k,v in raw.items()},means={k:v.mean(0).tolist() for k,v in raw.items()},
            **{name:{names[i]+names[j]:stat(a[:,h,j]-a[:,h,i]) for i,j in pairs} for h,name in enumerate(['Now','Next'])})
    return out
def tests(z):
    def win(k,m,h='Next',tol=0):return bool(z[k][h][m][1]>-tol)
    v={'opportunity':win('Life','GivenFresh')}
    for m in ['Fresh','Wrong','Persist','Add']:
        for h in ['Now','Next']:v[m+h]=win('Life','Loop'+m,h)
    for k in ['Start','Away','Return']:
        v[k+'Conflict']=win(k+'Conflict','LoopFresh','Now')
        v[k+'Surprise']=win(k+'Surprise','LoopContext','Now')
    for m in ['Lean','Flat']:v[m]=win('Life','Loop'+m)
    v['tolerance']=win('Life','LoopFlat','Now',.01)
    for k in ['EarlyReturn','LateReturn']:v[k]=win(k,'LoopIsolated','Next',.02)
    for h in ['Now','Next']:v['Old'+h]=win('Return','OldFresh',h)
    return v
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]));folder=BASE/'scores';folder.mkdir(exist_ok=True)
        (folder/(path(*args).stem+'.json')).write_text(json.dumps(row(*args),allow_nan=False))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==48
        z={key:summarize([json.loads((BASE/'scores'/(path(s,n,d).stem+'.json')).read_text()) for s in SEEDS]) for key,(n,d) in cases.items()}
        (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
        for key,v in z.items():
            print(key,'failed',[k for k,x in tests(v).items() if not x])
            for w in ['Life','Start','Away','Return','EarlyReturn','LateReturn']:
                print(w,np.round(v[w]['means']['regret'][1],4))
