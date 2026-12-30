from score import *
from pm8.interpret import history
def examples(s,n,d):
    r=read(s,n,d);y,c,z,e=inputs(r,d);pred,p,iso,dig,idig=play(r,d)
    assert np.array_equal(dig,r['digest']) and np.array_equal(idig,r['idigest'])
    assert np.array_equal(np.packbits(pred>=0,axis=-1),r['bits'])
    m=masks(y,c,p);h=history(y)
    def top(gain,window):
        return np.unravel_index(np.argmax(np.where(m[window],gain,-np.inf)),gain.shape)
    target=np.stack([y,np.roll(y,-1,axis=1)])
    cost=np.where(pred>=0,np.maximum(0,-target[:,None]),np.maximum(0,target[:,None]))
    now,later=cost
    picks=[('First world · cue wrong',top(now[1]-now[0],'StartConflict')),
           ('Other world · prior wrong',top(now[2]-now[0],'AwaySurprise')),
           ('Return · cue wrong',top(now[1]-now[0],'ReturnConflict')),
           ('Return · prior wrong',top(now[2]-now[0],'ReturnSurprise')),
           ('Return · old fit wins',top(later[0]-later[10],'EarlyReturn')),
           ('Return · flat fit wins',top(later[0]-later[7],'Return')),
           ('Return · context helps',top(later[1]-later[0],'Return')),
           ('Fixed observation',(n//4,2*L+197))]
    out=[]
    for label,(pair,t) in picks:
        count=10 if t<L else 11
        values=pred[:,:count,pair,t]
        alt=None
        if t>=2*L:
            values=np.column_stack([values,iso[:,pair,t-L]])
            alt=history(z)[pair,t-L]
        out.append(dict(label=label,t=int(t),pair=int(pair),h=h[pair,t],alt=alt,context=float(p[pair,t]),
            cue=float(c[pair,t]),gap=abs(float(y[pair,t])),truth=target[:,pair,t],estimates=values,
            actions=(values>=0).astype(int),ticks=y[pair,t-4:t+2] if t>=4 else np.r_[np.zeros(4-t),y[pair,:t+2]]))
    return out
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]));folder=BASE/'examples';folder.mkdir(exist_ok=True)
        (folder/(path(*args).stem+'.json')).write_text(json.dumps(examples(*args),default=lambda a:a.tolist(),allow_nan=False))
    else:
        for key,(n,d) in cases.items():
            for s in SEEDS:assert (BASE/'examples'/(path(s,n,d).stem+'.json')).is_file()
