from fork import *
import json
boot=np.random.default_rng(898).integers(24,size=(20000,24))
def stat(x):
    v=np.asarray(x).reshape(24,2)
    a=v.mean(1)
    l,h=np.quantile(a[boot].mean(1),[.025,.975])
    return dict(mean=a.mean(),lo=l,hi=h,median=np.median(a),wins=int(sum(a>0)),worst=a.min(),seed=int(a.argmin()),orders=v.mean(0).tolist(),values=a.tolist())
def field(m):
    return dict(mse=m.mean(0).tolist(),diff=[stat(v-m[:,0]) for v in m.T],zero=[stat(1-v) for v in m.T])
def target(i):
    r=load(i)
    x,y,z,a,b=r['inp'].T
    need=b<0
    f11=np.where(need,np.where(a<0,x,y),z)
    f01=np.where(need,np.where(a<0,y,x),z)
    return world(*divmod(i,2))[0][A+1:E+1,0],need,r['pol'][0]*(f11-.5*f01)
def make():
    assert all(len(list((BASE/name).glob('*.npz')))==48 for name in ('forks','runs'))
    rs=[load(i) for i in range(48)]
    fs=[read(i) for i in range(48)]
    y,need,comp=[np.stack(q) for q in zip(*(target(i) for i in range(48)))]
    p=np.stack([v['p'] for v in fs])
    err=(p-y[:,None])**2
    d={}
    for name,mask in [('all',np.ones_like(need)),('inner',need),('third',~need)]:
        m=np.stack([v[:,HOLD][:,f[HOLD]].mean(1) for v,f in zip(err,mask)])
        d[name]=field(m)
        d[name]['counts']=int(mask[:,HOLD].sum())
        if name=='all':
            d['matched']=[stat(m[:,a]-m[:,b]) for a,b in [(6,9),(7,10),(8,11)]]
            d['residual']=[stat(a) for a in (p[:,:,HOLD]*comp[:,None,HOLD]).mean(2).T]
    loss=np.stack([r['loss'] for r in rs])
    for lab,l,h,j in [('one',576,577,0),('early',577,584,0),('late',584,608,0),('allLive',576,608,0),
                        ('short',576,608,6),('return',608,640,0),('returnEarly',609,616,0),('oneOld',160,192,0),('twoOld',352,384,0),('threeOld',544,576,0)]:
        m=loss[:,:,l:h,j].sum(2)/((h-l)*64-int(h in CUT))
        d[lab]=field(m)
    d['curve']=np.nanmean(err[:,:6].reshape(48,6,32,64),axis=(0,3)).tolist()
    d['live']=(np.mean(loss[:,:,576:608,0],0)/np.r_[[64]*31,63]).tolist()
    change=np.stack([v['choice'][-1,0]!=len(r['dates'])-1 for r,v in zip(rs,fs)])
    d['change']=change.sum(0).tolist()
    d['rank']=np.bincount(np.concatenate([v['rank'] for v in fs])).tolist()
    d['pairChanged']=np.bincount(np.array([(v['pair']!=len(r['dates'])-1).sum() for r,v in zip(rs,fs)]),minlength=3).tolist()
    pos=lambda field,metric,keys:all(d[field][metric][i]['lo']>0 for i in keys)
    d['checks']=dict(output=pos('all','diff',[1,2,4,5,13]),branches=all(pos(k,'zero',[0]) for k in ['inner','third']),
        component=bool(d['residual'][0]['lo']>0),undo=pos('all','diff',[6,7]) and all(v['lo']>0 for v in d['matched'][:2]),
        initial=all(pos(k,'zero',[0]) for k in ['oneOld','twoOld','threeOld']),
        retained=all(pos(k,'diff',[7]) for k in ['short','return']),
        online=all(pos(k,'diff',[5,6]) for k in ['early','allLive']))
    return d
if __name__=='__main__':
    z=make()
    (BASE/'summary.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    def ci(u):return ' '.join(f"{u[k]:.4f}" for k in ['mean','lo','hi'])
    print(z['checks'],z['change'],z['pairChanged'])
    for i,name in enumerate(FORK):
        print(name,*[round(z[k]['mse'][i],4) for k in ['all','inner','third']],ci(z['all']['diff'][i]),ci(z['residual'][i]))
    print('matched',[ci(v) for v in z['matched']])
    for k in ('one','early','late','allLive','short','return','returnEarly','oneOld','twoOld','threeOld'):
        print(k,np.round(z[k]['mse'],4),[ci(z[k]['diff'][i]) for i in (5,6)])
