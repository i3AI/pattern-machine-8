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
    targets=world(i)[0][1::512]
    for j,name in enumerate(VISITS+['Life']):
        l,h=(t[j],t[j+1]) if j<len(VISITS) else (0,t[-1])
        windows=[('whole',l,h)]
        if j in CONTROL:windows.extend([('early',l,l+16),('first',l,l+256),('late',h-256,h)])
        for tag,u,v in windows:
            count=(v-u)*B-int(((t>u)&(t<=v)).sum())
            row={}
            for prefix in ('','cut'):
                parts={'loss':a[prefix+'loss'][:,u:v].sum(1)/count/n}
                if j in CONTROL:
                    axes=a[prefix+'axes'][:,u:v].sum(1)/count
                    parts['top']=axes[:,:4 if j==9 else 2].mean(1)
                    if j==9:
                        parts['old']=axes[:,:2].mean(1)
                        parts['new']=axes[:,2:].mean(1)
                for label,z in parts.items():
                    if prefix:row[prefix+' '+label]=z-row[label][:6]
                    else:row[label]=z;row['diff '+label]=z-z[0]
            sl=slice(u//16,v//16)
            # Equal weight per level. Motion is measured after the last outcome.
            motion=a['motion'][:,sl].mean((1,2,3))
            row['frame'],row['plane']=motion.T
            if j in CONTROL:
                err=(a['boundary'][:,sl]-targets[sl])@frames(i,j)[1].T
                boundary=(err**2).mean((1,2))
                row['before']=boundary[:1];row['twist']=boundary[1:2]-boundary[0]
                if tag=='late':row['recovered']=rows[name+' early']['top']-row['top']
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
        for w in ('A late','B late','Return early','Return late','Text1 whole','Ink1 whole','Text2 whole','Ink2 whole','Delay late','Intact late','Over late','Life whole'):
            for key in z[name][w]:
                if key.startswith(('diff','reuse')):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
