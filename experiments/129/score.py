from run import *
import json
draws=np.random.default_rng(931).integers(12,size=(20000,12))
weights=np.stack([(draws==i).sum(1) for i in range(12)],1)/12
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(weights@v,[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min().item(),seed=int(v.argmin()),values=v.tolist())
def windows(i):
    t=cut(i)//32
    for j,name in enumerate(VISITS):
        l,h=t[j:j+2]
        for label,start,end in [('whole',l,h),('first',l,l+16),('late',h-256,h)]:
            if j%2==0 and label=='late':continue
            yield name+' '+label,np.arange(start,end),min(j%2+j//7,2)
    yield 'Returning',np.concatenate([np.arange(t[j],t[j+1]) for j in (2,4,6)]),0
    yield 'Near pooled',np.concatenate([np.arange(t[j+1]-256,t[j+1]) for j in (1,5)]),1
    yield 'Lifetime',np.arange(t[-1]),3
def detail(i):
    a=load(i);rows={}
    for name,idx,v in windows(i):
        parts=[('All',list(range(5)))]
        if v==0:parts.extend([('Bits',[0,1]),('Prose',[0]),('Code',[1]),('Ink',[2])])
        if v==1:parts.extend([('Source',[0,1]),('Target',[2,3,4]),('Source0',[0]),('Source1',[1]),('Target0',[2]),('Target1',[3,4])])
        if name.startswith('Switch'):parts.extend([('Far',[4]),('Local',[2,3])])
        if v==2:parts.extend([('Cue',[0]),('Response',[1])])
        raw=a['totals'][:,idx].sum(1);count=a['count'][idx].sum(0)
        for region,k in parts:
            p,h,left,pick=(raw[:,k].sum(1)/count[k].sum()/[2,1,1,1]).T
            d=dict(prior=p,hidden=h,forecast=p-np.repeat(p[::4],4),remaining=h-np.repeat(h[::4],4),zero=1-p,left=left)
            if region.startswith('Source'):d.update(pick=pick,sampling=np.repeat(pick[::4],4)-pick)
            rows[name+' '+region]=d
    return rows
def main():
    by=[]
    for j in range(3):
        rows=[detail(i) for i in range(j,36,3)]
        by.append({w:{k:np.stack([a[w][k] for a in rows]) for k in r} for w,r in rows[0].items()})
    by.append({w:{key:by[2][w][key]-a for key,a in r0.items()} for w,r0 in by[0].items()})
    z={}
    for name,t in zip(('16','32','128','growth'),by):
        z[name]={w:{key:[stat(v) for v in arr.T] for key,arr in row.items()} for w,row in t.items()}
        print(name,*NAMES)
        for key,measure in [('Near pooled Target','prior'),('Switch late Far','prior'),('Switch late Local','prior'),('Near pooled Source','pick'),('Risk late Response','hidden'),('Returning Bits','prior'),('Returning Ink','prior')]:
            print(key,measure,*[round(a['mean'],6) for a in z[name][key][measure]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
