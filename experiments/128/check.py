from precheck import *
import json
def verify(i):
    a=load(i);x,kind,wire,signs,coin=world(i);times=a['time'];n=len(x[0]);t=cut(i)
    assert len(times)==40 and a['samples'].shape==(11,40,10,n)
    assert all(np.isfinite(v).all() for v in a.values())
    close(x[times],a['target']);close(coin[times],a['coin']);close(a['kind'],kind);close(wire,a['wire']);close(signs,a['signs'])
    close(a['count'].sum(1),n*16)
    costs=a['totals'];count=a['count']
    assert np.all((costs>=0)&(costs<=(count[:,:,None]*[8,4,1,1]+1e-8)))
    for m,r in enumerate(a['samples']):
        u,p,bid,mask,raw,slope,q,inside,d,pending=r.transpose(1,0,2)
        close(mask[:,::2]+mask[:,1::2],1.)
        close(mask[:,::2],coin[times]<.5+.25*np.sign(bid[:,::2]-bid[:,1::2]))
        close(p,np.clip(raw,-1.,1.))
        if m==1:close(bid,0.)
        if m==10:close(bid,wire.repeat(5,axis=0))
        close(u[2::5],np.where(mask,a['target'],p)[1::5])
        if m==0:
            close(pending[2::5],mask[1::5]);close(d[2::5],(mask*(a['target']-p))[1::5])
            close(bid[2::5],(bid+pending*(slope+q-bid)/32)[1::5])
    c=Agent(i,0)
    for l in range(0,len(x),512):
        data=x[l:l+512];co=coin[l:l+512]
        j=np.searchsorted(t[1:],l,side='right')
        ids=np.flatnonzero((times>=l)&(times<l+512))
        T=c.tree.T.copy()
        r=c.step(data,co,wire[j],bool(len(ids)))
        close(r[times[ids]-l],a['samples'][0,ids])
        u,p,bid,mask,raw,slope,q,inside,d,pending=r.transpose(1,0,2)
        labels=np.repeat(kind,2) if j%2==0 else np.arange(n//2)//(n//4) if j==7 else np.tile([0,1,2,3],n//8)
        error=(data-p)**2
        h=mask[:,::2].astype(bool)
        close(h,co<.5+.25*np.sign(bid[:,::2]-bid[:,1::2]))
        for k in ids:
            tick=times[k]-l
            W,D,G=c.blocks[tick//32].transpose(1,0,2,3)
            H,L=dense(T,W,n)
            close(D,L.transpose(0,2,1)@H);close(G,H.transpose(0,2,1)@H)
            J=np.hstack(H[:n//4]);out=J.copy()
            for h0 in range(0,n,4):out[h0:h0+4,h0:h0+4]=0
            chance=.5+.25*np.sign(bid[tick]-bid[tick,np.arange(n)^1])
            err=(data[tick]-raw[tick])*mask[tick]/chance
            close(slope[tick],2*d[tick]*(err@out));close(q[tick],d[tick]**2*(out**2).sum(0))
        for g in np.unique(labels):
            use=labels==g;ix=np.repeat(use,2)
            sl=slice(l//32,l//32+16)
            def sums(v):return v.reshape(16,-1).sum(1)
            vals=[error[:,ix],np.where(h,error[:,1::2],error[:,::2])[:,use],h[:,use],(mask*wire[j])[:,ix]]
            close(costs[0,sl,g],np.stack([sums(v) for v in vals],1))
            for side in range(2):
                vec=[sums(v[:,side::2][:,use]) for v in (slope,q,inside,d*d,pending)]
                close(a['credit'][sl,g,side],np.stack(vec,1))
    summary={}
    for name,blocks,groups in [
        ('Returning',np.hstack([np.arange(t[b],t[b+1],32)//32 for b in [2,4,6]]),{'All':[0,1,2],'Bits':[0,1],'Ink':[2],'Prose':[0],'Code':[1]}),
        ('Risk late',np.arange(t[-1]-8192,t[-1],32)//32,{'Cue':[0],'Response':[1]}),
        *[(name,np.hstack([np.arange(t[b]-8192,t[b],32)//32 for b in bs]),{'Target':[2,3],'Source':[0,1],'Source0':[0],'Source1':[1],'Target0':[2],'Target1':[3]}) for name,bs in [('Need late',[2]),('Switch late',[4]),('Return late',[6]),('Late combined',[2,4,6])]]]:
        for region,k in groups.items():
            sel=np.zeros_like(count,bool);sel[np.ix_(blocks,k)]=True
            d=count[sel].sum()
            e=np.array([m[sel].sum(0) for m in costs])/d
            record=dict(hidden=e[:,1],prior=e[:,0]/2,remaining=e[:,1]-e[0,1],forecast=(e[:,0]-e[0,0])/2)
            if region.startswith('Source'):record.update(pick=e[:,3],sampling=e[0,3]-e[:,3])
            summary[name+' '+region]=record
    return summary
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(930).choice(12,(20000,12))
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
        print(n,'forecasts, budgets, credit and sampling, domains and intervals verified',flush=True)
if __name__=='__main__':main()
