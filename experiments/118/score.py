from run import *
import json
draws=np.random.default_rng(924).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def detail(i):
    a=load(i);k,n=cfg(i);t=cut(i)//B;rows={}
    for j,name in enumerate(VISITS+['Life']):
        l,h=(t[j],t[j+1]) if j<len(VISITS) else (0,t[-1])
        windows=[('whole',l,h)]
        if j in (0,2,4,7,8,9):windows.extend([('early',l,l+16),('first',l,l+256),('late',h-256,h)])
        for tag,u,v in windows:
            count=(v-u)*B-int(((t>u)&(t<=v)).sum())
            row={}
            for prefix in ('','cut','erase'):
                sensory=a[prefix+'loss'][:,u:v].sum(1)/count/n
                parts={'loss':sensory}
                if j in (0,2,4,7,8,9):
                    axes=a[prefix+'axes'][:,u:v].sum(1)/count
                    parts['top']=axes.mean(1)
                    if j==7:parts['left'],parts['right']=axes.T
                    else:
                        d=delayed(i,j)
                        parts['slow']=axes[:,1-d];parts['fast']=axes[:,d]
                for label,z in parts.items():
                    if prefix:row[prefix+' '+label]=z-row[label][:8]
                    else:row[label]=z;row['diff '+label]=z-z[0]
            if j in (0,2,4,8,9):row['selective']=row['erase slow']-row['erase fast']
            maps=a['maps'][:,u//16:v//16,:-1,7]
            row['root']=maps[:,:,-1].mean(1)
            row['sites']=maps[:,:,:-1].mean((1,2))
            if j in (8,9):
                row['aligned']=row['root']*sign(i,j)
                row['sitealigned']=row['sites']*sign(i,j)
            rows[name+' '+tag]=row
    return rows
def main():
    by=[]
    for j in range(3):
        rows=[detail(i) for i in range(j,36,3)]
        by.append({w:{k:np.stack([a[w][k] for a in rows]) for k in r} for w,r in rows[0].items()})
    by.append({w:{key:by[2][w][key]-a for key,a in r0.items()} for w,r0 in by[0].items()})
    z={}
    for name,t in zip(('8','32','128','growth'),by):
        z[name]={w:{key:[stat(v) for v in arr.T] for key,arr in row.items()} for w,row in t.items()}
        print(name,*NAMES)
        for w in ('A late','B late','Return early','Return late','Text1 whole','Ink1 whole','Text2 whole','Ink2 whole','Fast late','Window late','Flip late','Life whole'):
            for key in z[name][w]:
                if key.startswith(('diff','reuse')):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
