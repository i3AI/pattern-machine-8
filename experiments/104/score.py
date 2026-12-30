from run import *
import json
boot=np.random.default_rng(914).integers(12,size=(20000,12))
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
    valid=counts.copy();valid[CUT[[0,2,4]]]-=[6,10,6]
    valid[CUT[1]:CUT[2]]=0;valid[CUT[3]:CUT[4]]=0
    series={}
    for g,a in [('Far',slice(0,None,16)),('Short',slice(6,None,16)),('All',slice(None))]:
        series[g]=[s[z][:,:,a].mean(2) for z in ['loss','wrong']]
    out={}
    for name,idx,group in windows():
        a,b=series[group]
        out[name]=dict(loss=a[:,idx].sum(1)/counts[idx].sum(),sign=b[:,idx].sum(1)/counts[idx].sum())
    e=s['stats'].sum(1)
    # matched late requests, error relative to zero, percent capped, decisions, packet count
    costs=np.column_stack([e[:,0],e[:,1]/e[:,2],e[:,4]/e[:,3],e[:,3],e[:,5],e[:,6],e[:,7],e[:,3]/(e[:,3]+e[:,8])])
    q=s['diag'].reshape(5,3,32,n,3).sum((2,3))
    return out,costs,q[1:]/q[0]
def stats(a):
    return [stat(v) for v in a.T]
def main():
    summary={};scales={}
    for z,n in enumerate([16,48,80]):
        a,c,d=zip(*(one(3*k+z) for k in range(12)))
        windows={}
        for name,v in a[0].items():
            windows[name]={q:field(np.stack([r[name][q] for r in a])) for q in v}
        raw=np.stack([r['Far late']['loss'] for r in a])
        scales[n]=raw-raw[:,0,None]
        diag=np.stack(d)
        summary[n]=dict(windows=windows,costs=np.mean(c,axis=0).tolist(),relative=stats(np.stack(c)[:,:,1]),
            projection=[[stats(diag[:,m,j]) for j in range(3)]+[stats(diag[:,m].mean(1))] for m in range(4)],
            growth=stats(scales[n]-scales[16]),lateSavings=stats(raw-raw[:,5,None]))
        print(n,'projected losses',np.round(diag.mean((0,2)),5),'packet errors',np.round(np.mean(c,axis=0)[:,1:3],5))
        for k in ['Far late','First late','Long late','Return late','Short late','Text','Ink']:
            v=windows[k]['loss']
            print(k,np.round(v['mean'],5))
            if k=='Far late':print(np.round([[j[u] for u in ('mean','lo','hi','wins')] for j in v['diff']],5))
    (BASE/'summary.json').write_text(json.dumps(summary,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
