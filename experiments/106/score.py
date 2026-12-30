from run import *
import json
draws=np.random.default_rng(916).integers(12,size=(20000,12))
pairs=np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)])
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def cells(v):
    # v ends in 12 x 2. Energy up to and including lag 3.
    c=v[...,0].reshape(*v.shape[:-2],4,3)
    s=v[...,1].reshape(c.shape)
    z=np.zeros_like(c)
    e=0
    for t in range(4):
        a=np.ones(c.shape[:-1])*(t==0)
        for j in range(3):
            u=c[...,j];h=s[...,j]
            a,z[...,j]=u*a+h*z[...,j],h*a-u*z[...,j]
        e=e+a*a
    return e.mean(-1)
def interactions(y,pol):
    x,z,c=pairs.T
    a=y@(x*c)/8
    b=y@(z*c)/8
    return .8*pol*(a-b)-a*a-b*b
def actions(data):
    x,y,c,z,pol=data['label'].T
    l,r=np.moveaxis(data['cases'][:,:,16:18],-1,0)
    prob=.5+.5*c*np.sign(abs(l)-abs(r))
    return .5+.5*prob*np.sign(np.where(c>0,l,r))*z*np.where(c>0,x,y)
def detail(i,data):
    k,n=cfg(i)
    q=data['cases'];p=data['label'][:,4]
    gain=interactions(q[:,:,:8],p)
    reset=gain[[0,5]]-interactions(q[[0,5],:,8:16],p)
    action=actions(data)
    maps=data['maps'].reshape(2,-1,16,12,2)
    energies=cells(maps)
    original=cells(angles(i,0)).reshape(n//16,16)
    b,r,d,w,_=data['spec'].T
    diff=energies-original[r]
    cue=np.arange(16)==14
    early=np.stack([v[:,mask].mean(1) for mask in [cue,~cue] for v in [original[r]]],1)
    counts=np.full(NB,B);counts[CUT[1:]-1]-=1
    result={}
    def losses(blk,sites):
        return {z:data[z][:,blk][:,:,sites].mean(2).sum(1)/counts[blk].sum() for z in ['loss','wrong']}
    for nm,l,h in zip(['First','Text','Middle','Ink','Return'],CUT[:-1],CUT[1:]):
        result[nm+' population']=losses(np.arange(l,h),slice(None))
    result['Life']=losses(np.arange(NB),slice(None))
    for window in ['entry','early','late','all']:
        by={}
        for j in range(3):
            l,h=CUT[2*j:2*j+2]
            blk={'entry':np.arange(l,l+1),'early':np.arange(l+1,l+8),'late':np.arange(h-32,h),'all':np.arange(l,h)}[window]
            name=['First','Middle','Return'][j]+' '+window
            result[name+' short']=losses(blk,slice(6,None,16))
            result[name+' all']=losses(blk,slice(None))
            result[name+' far']=losses(blk,slice(0,None,16))
            for dist in (4,8):
                grp=np.arange(dist//4-1,n//16,2)
                wait=4+4*((k+grp[0]+j)%2)
                z=losses(blk,(16*grp+16)%n)
                if window!='all':
                    take=np.isin(b//64,blk)&(d==dist)
                    assert np.all(w[take]==wait) and take.sum()==4*len(blk)*len(grp)
                    z.update(I=gain[:,take].mean(1),drop=reset[:,take].mean(1))
                    if wait==dist:z['action']=action[:,take].mean(1)
                    for a,mask in enumerate([cue,~cue]):
                        z[['cue','rest'][a]]=np.r_[early[take,a].mean(),energies[:,take][:,:,mask].mean((1,2)),diff[:,take][:,:,mask].mean((1,2))]
                result[name+' d'+str(dist)]=z
                by.setdefault((dist,wait),[]).append(z)
        def avg(records):
            return {a:np.mean([v[a] for v in records],0) for a in records[0] if all(a in v for v in records)}
        for (dist,wait),items in by.items():
            result[f'{dist}/{wait} '+window]=avg(items)
        for wait in (4,8):
            result[f'w{wait} '+window]=avg([avg(by[dist,wait]) for dist in (4,8)])
        for kind in ['short','all','far']:
            result[kind+' '+window]=avg([result[z+' '+window+' '+kind] for z in ['First','Middle','Return']])
    return result
def aggregate(arrays):
    tab={}
    for name in arrays[0]:
        fields={}
        for key in arrays[0][name]:
            if not all(key in a[name] for a in arrays):continue
            val=np.stack([a[name][key] for a in arrays])
            fields[key]=val
            if key in ['loss','wrong','I','action']:
                fields[key+' gain']=(val-val[:,0:1])*(1 if key in ['loss','wrong'] else -1)
                fields[key+' joint']=fields[key+' gain'][:,6:7]-fields[key+' gain'][:,5:6]
        tab[name]=fields
    return tab
def report(z):
    return {name:{key:[stat(a) for a in vals.T] for key,vals in fields.items()} for name,fields in z.items()}
def main():
    def pooled(j):
        return aggregate([detail(i,load(i)) for i in range(j,24,2)])
    a,b=pooled(0),pooled(1)
    diff={k:{v:b[k][v]-a[k][v] for v in a[k]} for k in ['w8 late','w4 late','8/8 late','4/4 late']}
    out=dict(small=report(a),large=report(b),change=report(diff))
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    for nm in ['small','large','change']:
        print(nm,*NAMES)
        for name in ['w8 late','4/4 late','4/8 late','8/4 late','8/8 late','short late','Text population','Ink population','Life']:
            if name not in out[nm]:continue
            for m in ('loss','I','drop','action'):
                if m in out[nm][name]:
                    print(name,m,*[round(v['mean'],5) for v in out[nm][name][m]])
if __name__=='__main__':main()
