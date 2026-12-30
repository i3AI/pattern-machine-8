from run import *
import json
draws=np.random.default_rng(929).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min().item(),seed=int(v.argmin()),values=v.tolist())




def windows(i):
    t=cut(i)//32
    for j,name in enumerate(VISITS):
        l,h=t[j:j+2]
        for label,sl in [('whole',slice(l,h)),('first',slice(l,l+16)),('late',slice(max(l,h-256),h))]:
            if j%2==0 and label=='late':continue
            yield name+' '+label,np.arange(t[-1])[sl],j%2
    yield 'Returning',np.concatenate([np.arange(t[j],t[j+1]) for j in (2,4,6)]),0
    yield 'Late combined',np.concatenate([np.arange(t[j+1]-256,t[j+1]) for j in (1,3,5)]),1
    yield 'Lifetime',np.arange(t[-1]),2
def detail(i):
    a=load(i);rows={}
    for name,idx,v in windows(i):
        regions=[('All',[0,1,2])]
        if v==0:regions.extend([('Bits',[0,1]),('Prose',[0]),('Code',[1]),('Ink',[2])])
        if v==1:regions.extend([('Cue',[0]),('Response',[1])])
        raw=a['totals'][:,idx].sum(1);exp=a['diagnostic'][idx].sum(0)
        count=a['count'][idx].sum(0)
        for region,k in regions:
            n=count[k].sum()
            y=raw[:,k].sum(1)/n/[2,1,1,2];e=exp[k].sum(0)/n
            r={s:y[:,j] for j,s in enumerate(MEASURES)}
            r.update(advantage=y[:,1]-y[0,1],predict=y[:,0]-y[0,0],expected=e,matched=e-e[0])
            np.testing.assert_allclose(e[1],y[0,0],atol=1e-10)
            rows[name+' '+region]=r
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
        for key in ('Late combined Response','Returning Bits','Returning Ink'):
            print(key,*[round(a['mean'],6) for a in z[name][key]['advantage']])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
