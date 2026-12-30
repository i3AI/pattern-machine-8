from precheck import *
import json
def verify(i):
    a=load(i);x,kind,template,coin=world(i);times=a['time'];n=len(x[0]);t=cut(i)
    assert len(times)==35 and a['samples'].shape==(10,35,9,n)
    assert all(np.isfinite(v).all() for v in a.values())
    close(x[times],a['target']);close(coin[times],a['coin']);close(a['kind'],kind);close(template,a['template'])
    close(a['count'].sum(1),n*16)
    costs=a['totals'];count=a['count']
    assert np.all((costs>=0)&(costs<=(count[:,:,None]*[8,4,1,2]+1e-8)))
    close(a['diagnostic'][:,:,1],costs[0,:,:,0]/2)
    close(a['diagnostic'][:,:,0]+a['diagnostic'][:,:,3],costs[0,:,:,0])
    assert (a['diagnostic'][:,:,4,None]<=a['diagnostic'][:,:,:4]+1e-10).all()
    for m,r in enumerate(a['samples']):
        u,z,p,bid,mask,low,raw,risk,err=r.transpose(1,0,2)
        close(mask[:,::2]+mask[:,1::2],1.)
        close(mask[:,::2],coin[times]<.5+.25*np.sign(bid[:,::2]-bid[:,1::2]))
        close(p,np.clip(raw,-1.,1.));close(err,.25*(a['target']-p)**2*mask)
        if m==1:close(bid,0.)
        if m==4:close(bid,low)
        if m in (0,5,7,9):close(bid,risk.clip(0,1))
        if m==6:close(bid,risk[:,np.arange(n)^1].clip(0,1))
        close(u[2::5],np.where(mask,a['target'],0 if m==7 else p)[1::5])
    # Reevaluate the entire Cost policy by selecting one coordinate per pair.
    c=Agent(i,0)
    for l in range(0,len(x),512):
        d=x[l:l+512];co=coin[l:l+512]
        r=c.step(d,co)
        ids=np.flatnonzero((times>=l)&(times<l+512))
        close(r[times[ids]-l],a['samples'][0,ids])
        u,z,p,bid,mask,low,raw,risk,err=r.transpose(1,0,2)
        error=(p-d)**2
        left=mask[:,::2].astype(bool)
        labels=np.repeat(kind,2) if np.searchsorted(t,l,side='right')%2 else np.arange(n//2)//(n//4)
        probability=lambda v:np.where(v[:,::2]>v[:,1::2],.75,np.where(v[:,::2]<v[:,1::2],.25,.5))
        both=np.stack([error[:,::2],error[:,1::2]],2)
        mse=np.where(left,both[:,:,1],both[:,:,0])
        ev=np.stack([(1-q)*both[:,:,0]+q*both[:,:,1] for q in
            (probability(bid),.5,probability(low),1-probability(bid),probability(error))],2)
        for tp in np.unique(labels):
            idx=labels==tp;sl=slice(l//32,l//32+16)
            def sums(y):
                v=y[:,idx]
                return v.reshape(16,32,-1,*v.shape[2:]).sum((1,2))
            close(a['diagnostic'][sl,tp],sums(ev))
            close(costs[0,sl,tp],np.stack([sums(both.sum(2)),sums(mse),sums(left),
                sums(((bid-error/4)**2).reshape(512,-1,2).sum(2))],1))
    # Registered primary windows by direct grouping of saved block sums.
    out={}
    for key,ids,fields in [
        ('Returning',np.hstack([np.arange(t[b],t[b+1],32)//32 for b in [2,4,6]]),{'All':[0,1,2],'Bits':[0,1],'Ink':[2],'Prose':[0],'Code':[1]}),
        *[(name,np.hstack([np.arange(t[b]-8192,t[b],32)//32 for b in bs]),{'Cue':[0],'Response':[1]}) for name,bs in [('Signal late',[2]),('Reverse late',[4]),('Return late',[6]),('Late combined',[2,4,6])]]]:
        for name,k in fields.items():
            sel=np.zeros_like(count,bool);sel[np.ix_(ids,k)]=True
            d=count[sel].sum()
            e=np.array([m[sel].sum(0) for m in costs])/d
            h=a['diagnostic'][sel].sum(0)/d
            out[key+' '+name]=dict(remaining=e[:,1],prior=e[:,0]/2,advantage=e[:,1]-e[0,1],predict=(e[:,0]-e[0,0])/2,matched=h-h[0])
    return out
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(929).choice(12,(20000,12))
    for s,n in enumerate(WIDTHS+['growth']):
        if s<3:
            rows=[verify(i) for i in range(s,36,3)]
            if s==0:small=rows
        else:
            rows=[{w:{k:np.subtract(d[k],a[w][k]) for k in d} for w,d in b.items()} for a,b in zip(small,rows)]
        for w,d in rows[0].items():
            for k in d:
                for m,b in enumerate(np.array([r[w][k] for r in rows]).T):
                    ref=z[str(n)][w][k][m]
                    close(b,ref['values'])
                    close(np.quantile(b[ids].mean(1),[.025,.975]),[ref['lo'],ref['hi']])
                    close([b.mean(),np.median(b),b.min()],[ref['mean'],ref['median'],ref['worst']])
                    assert int(sum(b>0))==ref['wins']
        print(n,'forecasts, budgets, expected purchases, domains and intervals verified',flush=True)
if __name__=='__main__':main()
