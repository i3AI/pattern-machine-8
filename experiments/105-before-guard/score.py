from run import *
import json
boot=np.random.default_rng(915).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,)
    l,h=np.quantile(v[boot].mean(1),[.025,.975])
    return dict(mean=v.mean(),lo=l,hi=h,median=np.median(v),wins=int(sum(v>0)),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def field(m,reverse=False):
    return dict(mean=m.mean(0).tolist(),diff=[stat((v-m[:,0])*(-1 if reverse else 1)) for v in m.T])
def windows():
    for j,label in enumerate(['First','Text','Long','Ink','Return']):
        l,h=CUT[j:j+2]
        yield label,np.arange(l,h),('All' if j%2 else 'Far')
        if j%2:continue
        for k,b in [('entry',np.arange(l,l+1)),('early',np.arange(l+1,l+8)),('late',np.arange(h-32,h))]:
            yield label+' '+k,b,'Far'
    for a in ['Far','Short','All']:
        for w,q in [('all',768),('late',32)]:
            yield a+' '+w,np.concatenate([np.arange(h-q,h) for h in CUT[1::2]]),a
    yield 'Life',np.arange(NB),'All'
def one(i):
    k,n=cfg(i);s=load(i)
    counts=np.full(NB,64);counts[CUT[1:]-1]-=1
    series={}
    for g,a in [('Far',slice(0,None,16)),('Short',slice(6,None,16)),('All',slice(None))]:
        series[g]=[s[z][:,:,a].mean(2) for z in ['loss','wrong']]
    out={}
    for name,idx,group in windows():
        a,b=series[group]
        out[name]=dict(loss=a[:,idx].sum(1)/counts[idx].sum(),sign=b[:,idx].sum(1)/counts[idx].sum())
    return out,queries(s)
KEYS=['Recovery','Selector','Source','Short','Recover all','Selector all','Address','Swap sign','Swap address','Recover swap','Ideal recovery','Ideal selector','Ideal source','Ideal short']
def decisions(q,label,finite):
    # Broadcast every comparison over (method, origin, section).
    x,y,c,z,u,v,pol,w=np.moveaxis(label,-1,0)
    noise=z*np.where(c>0,x,y) # polarity times realized flip
    def slope(j,k=1):
        r=q[...,j,:]
        return (r[...,k+1]-r[...,k+2])/2 if finite and j!=6 else r[...,k]
    def addr(j):
        a=slope(j);b=slope(j,4)
        return np.sign(abs(a)-abs(b)),np.sign(a),np.sign(b)
    r=np.sign(slope(0));d=np.sign(slope(2));a,l,h=addr(4)
    rec=.5+.5*z*c*r
    sel=.5+.25*(x-y)*noise*d
    np.testing.assert_array_equal(sel[:,x!=y],(.5+.5*z*c*d)[:,x!=y])
    pick=.5+.5*a*c
    src=.5+.5*noise*pick*np.where(c>0,l,h)
    short=.5+.5*u*v*np.sign(slope(6))
    change=lambda a,b:(1-a*b)*.5
    ideal=(1+noise*pol)*.5
    return np.stack(np.broadcast_arrays(rec,sel,src,short,rec,sel,pick,
        change(d,np.sign(slope(3))),change(a,addr(5)[0]),change(r,np.sign(slope(1))),
        ideal,ideal,ideal,.5+.5*u*v*w),-1),(r,d,a,l,h)
def queries(s):
    q=s['cases'];labels=s['label']
    mask=labels[...,0]!=labels[...,1]
    a,(r,d,j,l,h)=decisions(q,labels,False)
    b,(rr,dd,jj,ll,hh)=decisions(q,labels,True)
    same=.25*(1+j)*(1+jj)*(.5+.5*l*ll)+.25*(1-j)*(1-jj)*(.5+.5*h*hh)
    disagree=np.stack([.5-.5*r*rr,.5-.5*d*dd,1-same],-1)
    out={}
    for g,label in enumerate(['First','Long','Return']):
        for window,sl in [('early',slice(g*160,g*160+32)),('late',slice(g*160+32,g*160+160))]:
            def reduce(v):
                scores=v[:,sl].mean((1,2))
                columns=[0,1,7,9,10,11] if v.shape[-1]>3 else [0,1]
                scores[:,columns]=v[:,sl][:,mask[sl]].mean(1)[:,columns]
                return scores
            out[label+' '+window]=(reduce(a),reduce(b),reduce(disagree))
    out['Primary']=tuple((a+b)/2 for a,b in zip(out['First late'],out['Return late']))
    return out
def summary(v):
    return [stat(a) for a in v.T]
def main():
    Z={};primary=[]
    for j,n in enumerate([16,80]):
        w,q=zip(*(one(2*k+j) for k in range(12)))
        live={name:{k:field(np.stack([a[name][k] for a in w])) for k in val} for name,val in w[0].items()}
        probe={}
        for name in q[0]:
            a,b,d=[np.stack([p[name][r] for p in q]) for r in range(3)]
            u={k:summary(a[:,:,i]) for i,k in enumerate(KEYS)}
            for i,k in enumerate(KEYS[:3]):
                u[k+' finite']=summary(b[:,:,i])
                u[k+' gap']=summary(b[:,:,i]-a[:,:,i])
                u[k+' disagreement']=summary(d[:,:,i])
            for i,k in enumerate(KEYS[:4]):
                for m in [0,3]:
                    u[k+' '+NAMES[m]]=summary(a[:,m:m+1,i]-a[:,:,i])
                u[k+' excess']=summary(a[:,:,i]-(.7 if i==2 else .5))
            probe[name]=u
            if name=='Primary':
                primary.append(a)
                for k in KEYS[:4]:
                    print(n,k,np.round([[v[z] for z in ('mean','lo','hi')] for v in u[k]],4))
                    for m in [0,3]:print(NAMES[m],np.round([x['lo'] for x in u[k+' '+NAMES[m]]],4))
        Z[n]=dict(live=live,probe=probe)
    Z['growth']={k:summary(primary[1][:,:,i]-primary[0][:,:,i]) for i,k in enumerate(KEYS[:4])}
    (BASE/'summary.json').write_text(json.dumps(Z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
