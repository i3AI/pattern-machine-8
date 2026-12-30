from run import *
import json
boot=np.random.default_rng(913).integers(12,size=(20000,12))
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
def events(fire):
    t,i=np.nonzero(fire.T); # site-major, then time
    n=fire.shape[1]
    prev=np.where(t==np.roll(t,1),np.roll(i,1),-1)
    d=i-prev
    follows=fire[(i-1)%T,(t+1)%n].astype(bool)&(i>0)
    hist=np.bincount(d,minlength=65)
    left=T-1-i[np.r_[t[1:]!=t[:-1],True]]
    assert len(left)==n and np.all((left>=0)&(left<64))
    return np.r_[len(d)/n,follows.mean(),(d==64).mean(),d.mean(),left.mean(),hist]
def one(i):
    k,n=cfg(i);s=load(i)
    counts=np.full(NB,64);counts[CUT[1:]-1]-=1
    valid=counts.copy();valid[CUT[[0,2,4]]]-=[6,10,6]
    valid[CUT[1]:CUT[2]]=0;valid[CUT[3]:CUT[4]]=0
    series={}
    for g,a in [('Far',slice(0,None,16)),('Short',slice(6,None,16)),('All',slice(None))]:
        series[g]=[s[z][:,:,a].mean(2) for z in ['loss','wrong']]
    out={}
    for name,idx,group in windows():
        a,b=series[group]
        out[name]=dict(loss=a[:,idx].sum(1)/counts[idx].sum(),sign=b[:,idx].sum(1)/counts[idx].sum())
        if valid[idx].sum():
            for j,r in enumerate(['x','y','cue','joint','short']):
                out[name][r]=s['access'][:,idx,j].sum(1)/(valid[idx].sum()*(n//16))
    stats=np.stack([events(np.unpackbits(f,axis=0)) for f in s['fire']])
    return out,stats
def main():
    summary={};scales={}
    for z,n in enumerate([16,48,80]):
        a,s=zip(*(one(3*k+z) for k in range(12)))
        windows={}
        for name,v in a[0].items():
            windows[name]={q:field(np.stack([r[name][q] for r in a]),q not in ['loss','sign']) for q in v}
        raw=np.stack([r['Far late']['loss'] for r in a])
        scales[n]=raw-raw[:,0,None]
        m=raw.mean(0)
        summary[n]=dict(windows=windows,events=np.mean(s,axis=0).tolist(),
            fraction=float((m[4]-m[0])/(m[4]-m[5])) if m[4]>m[5] else None,
            growth=[stat(v) for v in (scales[n]-scales[16]).T])
        print(n,'events',np.round(np.mean(s,axis=0)[:4,:5],4),flush=True)
        for key in ['Far late','First late','Long late','Return late','Short late','Text','Ink']:
            w=windows[key]
            print(key,np.round(w['loss']['mean'],5))
            if key=='Far late':
                print('access',np.round(w['x']['mean'],4))
                print('intervals',np.round([[d[f] for f in ['mean','lo','hi']] for d in w['loss']['diff']],5))
    (BASE/'summary.json').write_text(json.dumps(summary,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
