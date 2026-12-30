"""Control for stabilizing at the familiar zero setpoint without tracking a new request."""
from score import *
def zero(s,k,d):
    a,_,r,_,desc=prepare(s,k,d)
    _,x,pay,e,j=sensing(s,k,a,r)
    env=world(s,k,d);env['goal']*=0
    logs,(fast,slow),_=act(desc,a['cue'],r['mem'],r['sim'],a['opts'],pay,x[0],e,j,**env)
    saved={key:logs[key][0] for key in ('choice','level','horizon','pred','port','future')}
    saved.update(fast=fast[:,0],slow=slow[:,0])
    np.savez_compressed(BASE/'zero'/path(s,k,d).name,**saved)
def windows(r):
    m=masks(r)
    return {**{w:m[w] for w in ['Novel','First','LateLong','LateShort']},
        'Opening':m['Novel']&(np.arange(N)%32<7),'Settled':m['Novel']&(np.arange(N)%32>=7)}
def row0(s,k,d):
    r=read(s,k,d)
    with np.load(BASE/'zero'/path(s,k,d).name) as a:
        assert np.array_equal(a['choice'][:3072],r['choice'][0,:3072])
        assert np.array_equal(a['level'][:3073],r['level'][0,:3073])
        levels=np.stack([r['level'][0,:-1],a['level'][:-1]])
        gain=r['reward'][np.arange(N),np.stack([r['choice'][0],a['choice']])]
    err=(levels-r['goal'])**2
    val=np.stack([gain-2*err,gain,err,np.sign(r['goal'])*levels])
    return {w:val[...,m].mean(-1) for w,m in windows(r).items()}
def merge():
    output={}
    for key,(k,d) in cases.items():
        output[key]={}
        rows=[row0(s,k,d) for s in SEEDS]
        for w in rows[0]:
            raw=np.stack([a[w] for a in rows])
            diff=raw[:,:,0]-raw[:,:,1];diff[:,2]*=-1
            output[key][w]=dict(raw=raw.tolist(),means=raw.mean(0).tolist(),
                **{n:stat(v) for n,v in zip(['utility','payoff','deviation','tracking'],diff.T)})
            print(key,w,np.round(np.array([stat(v)[:3] for v in diff.T]),4).tolist())
    (BASE/'diagnosis.json').write_text(json.dumps(output,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:zero(*job(int(sys.argv[1])))
    else:merge()
