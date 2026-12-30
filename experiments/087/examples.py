from audit import *
def independent(r):
    j=r['choice'];y=r['reward'];t=np.arange(N)
    actual=np.take_along_axis(y.T,j,axis=0)
    x=r['state'][:,:,0].copy();x[:,2304:4352]=r['state'][:,2304:4352,1]
    dev=(x[:,:N]-r['goal'])**2
    proj=r['projection'].repeat(B,1)
    coords=proj@r['mix'].T
    mag=np.linalg.norm(coords,axis=-1)
    cos=np.divide(coords[:,t,r['need']],mag,out=np.zeros_like(mag),where=mag>0)
    dest=t+r['horizon'];mature=dest<=N
    future=np.take_along_axis(x,np.minimum(dest,N),axis=1)
    raw=dict(utility=actual-2*dev*(t<5120),payoff=actual,deviation=dev,regret=y.max(1)-actual,
             align=cos,level=(r['issued']-x[:,:N])**2,hit=r['horizon']==r['delay'],forecast=(future-r['future'])**2,
             changed=r['choice']!=j[6],port=r['truth'][0,t,r['port']]!=0)
    rows={}
    for w,idx in dict(Active=t[:5120],Familiar=t[:3072],Novel=t[3072:5120],Switch=t[2304:4352],Return=t[4352:5120],
         EarlyB=t[2304:2432],LateB=t[2432:2816],EarlyA=t[4352:4480],LateA=t[4480:4864],Start=t[:128],
         First=t[3072:3200],Release=t[5120:],EarlyRelease=t[5120:5248],Both=np.r_[2304:2816,4352:4864],
         Updated=t[5120:][r['visit'][5120:]>2]).items():
        v=dict(count=len(idx),mature=mature[:,idx].sum(1),work=r['work'][idx].mean(),energy=r['energy'][idx].mean())
        for name,values in raw.items():
            if name=='forecast':v[name]=np.array([line[idx][ok[idx]].mean() for line,ok in zip(values,mature)])
            else:v[name]=values[:,idx].mean(1)
        if idx.min()>=5120:
            v['mute']=actual[0,idx].mean()-y[idx,r['muted'][idx]].mean()
            v['uniform']=actual[0,idx].mean()-y[idx[:,None],r['forced'][idx]].mean()
        rows[w]=v
    return rows,raw,x,cos,future
def make(s,k,d):
    r,logs,a,inputs,flip,mass=verify(s,k,d)
    planned,raw,x,cos,future=independent(r)
    t=np.arange(END);h=r['horizon'][0,t].astype(int)
    sign=np.where(flip[t],-1,1)
    f=logs['future'][0,t]*sign[:,None];goal=r['goal'][t]
    other=(logs['pred'][0,t]-2*(f-goal[:,None])**2).argmax(1)
    pick=r['choice'][0,t];y=r['reward'][t]
    delta=y[t,other]-y[t,pick]
    z=r['state'][0,t,:2].copy()
    # Change a single receipt. Past and later receipts and innovations remain factual.
    for step in range(8):
        u=t+step;arrival=mass[0,u]+(r['delay'][t]==step+1)*delta*r['ctx'][t]
        first=np.where(r['tone'][u],1.8*np.tanh((.92*z[:,0]+.34*arrival)/1.8),.84*z[:,0]+.3*arrival)
        temp=np.column_stack([first,.68*z[:,1]-.38*arrival])+r['noise'][u,:2]
        z=np.where((h>step)[:,None],temp,z)
    alt=z[t,r['need'][t+h]];base=future[0,t]
    same=(other==pick)|(r['delay'][t]>h)
    eq(alt[same],base[same])
    gain=delta-2*((alt-goal)**2-(base-goal)**2)
    gain[other==pick]=0
    diag=dict(flip=flip[t],changed=other!=pick,cos=cos[0,t],oriented=cos[0,t]*sign,gain=gain)
    exploratory={w:{name:v[mask[:END]].mean() for name,v in diag.items()} for w,mask in masks(r).items() if mask[:END].any()}
    def store(folder,data):
        (BASE/folder/path(s,k,d).with_suffix('.json').name).write_text(json.dumps(data,default=lambda v:v.tolist(),allow_nan=False))
    store('scores',[planned,exploratory])
    # Save compact per-decision data for the diagnostic.
    np.savez_compressed(BASE/'sign'/path(s,k,d).name,flip=flip[:END],other=other.astype('b'),alt=alt,gain=gain)
    moments=[2304,2496,3072,4352,4544,int(gain[12:].argmax())+12 if gain.max()>0 else 2496,int(gain[12:].argmin())+12 if gain.min()<0 else 2496,5120]
    examples=[]
    for u in moments:
        b=u//64;sl=slice(u-12,u+17)
        hz=r['horizon'][:,u].astype(int)
        row=dict(t=u,delay=int(r['delay'][u]),goal=r['goal'][u],ctx=int(r['ctx'][u]),law='Tone' if r['tone'][u] else 'Motion',
            level=x[:,sl],targets=r['goal'][sl],offset=r['delay'][sl],panel=logs['obs'][:,u],direction=r['projection'][:,b],
            truth=r['mix'][r['need'][u]],need=int(r['need'][u]),estimate=r['issued'][:,u],cos=cos[:,u],cost=r['cost'][:,u],
            pred=logs['pred'][:,u],future=logs['future'][:,u],actual=future[:,u],pay=r['reward'][u],choice=r['choice'][:,u],
            port=r['port'][:,u],horizon=hz,reading=inputs[0,u],cue=a['cue'][u],mem=r['mem'][u],
            receipt=raw['payoff'][:,sl]*r['ctx'][sl],arrive=mass[:,u-13:u+16],
            flip=bool(flip[u]) if u<END else False,other=int(other[u]) if u<END else int(r['choice'][0,u]),
            alt=alt[u] if u<END else future[0,u],gain=gain[u] if u<END else 0.)
        examples.append(row)
    store('examples',examples)
    print('audited',s,k,d,flush=True)
if __name__=='__main__':make(*job(int(sys.argv[1])))
