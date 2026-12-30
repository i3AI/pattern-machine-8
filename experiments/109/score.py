from run import *
import json
draws=np.random.default_rng(919).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
WINDOWS={'Fresh':(960,961),'Primary':(960,1088),'Long late':(1568,1600),'Ink':(1600,1664),
    'Return early':(1664,1792),'Return late':(2400,2432),'Lifetime':(960,2432)}
def detail(a):
    d={}
    for name,(l,h) in WINDOWS.items():
        start,end=l-SWITCH,h-SWITCH
        count=64*(end-start)-sum((CUT>l)&(CUT<=h))
        row={}
        mask=(MUTE>=l)&(MUTE<h)
        has=(mask.sum()==h-l)
        if has:row['energy']=a['energy'][:,mask].mean(1)
        for key in ('loss','wrong'):
            for group,sl in [('far',slice(0,None,16)),('short',slice(6,None,16)),('all',slice(None))]:
                v=a[key][:,start:end,sl].sum(1).mean(1)/count
                row[key+' '+group]=v
                if has:row['mute '+key+' '+group]=a['alt'+key][:,mask,sl].sum(1).mean(1)/count-v
            row[key+' joint']=(row[key+' far']+row[key+' short'])/2
            for g in ('far','short','all','joint'):
                z=row[key+' '+g];row[key+' gain '+g]=z-z[0]
        d[name]=row
    L=d['Fresh']['loss all']
    actual=(L[5]-L[:4])/2
    predicted=.25**2*a['estimate'].sum(1)/(64*a['first'].shape[-1])
    past=.25**2*a['parts'][-32:].sum(2).mean(0)/(64*a['first'].shape[-1])
    d['Proposal']=dict(actual=actual,predicted=predicted,past=past,freshMatch=(actual*predicted>0).astype(float),
        pastMatch=(actual*past>0).astype(float),movement=np.linalg.norm(a['A'][-1]-a['A'][0],axis=(-2,-1)).mean(1))
    return d
def main():
    z={};by=[]
    for j,n in enumerate(['16','80']):
        rows=[detail(load(i)) for i in range(j,24,2)]
        table={w:{key:np.stack([r[w][key] for r in rows]) for key in r0} for w,r0 in rows[0].items()}
        by.append(table)
    by.append({w:{key:by[1][w][key]-a for key,a in r0.items()} for w,r0 in by[0].items()})
    for name,t in zip(('16','80','growth'),by):
        z[name]={w:{key:[stat(v) for v in arr.T] for key,arr in row.items()} for w,row in t.items()}
        print(name,*NAMES)
        for w in ['Fresh','Primary','Long late','Ink','Return early','Return late','Proposal']:
            for key in (t[w] if w=='Proposal' else ('loss far','loss gain far','loss gain joint','loss short','loss all','mute loss far','energy')):
                if key in t[w]:print(w,key,*[round(v['mean'],7) for v in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
