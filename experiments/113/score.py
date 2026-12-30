from run import *
import json
draws=np.random.default_rng(923).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def detail(i):
    a=load(i);n=cfg(i)[1];rows={};c=cut(i)
    for j,name in enumerate(VISITS+['Life']):
        l,h=(c[j],c[j+1]) if j<5 else (0,c[-1])
        windows=[('whole',l,h)]
        if j in (0,2,4):windows.extend([('early',l,l+4),('late',h-32,h),('matched',l+24,l+32) if n==16 else ('matched',h-32,h)])
        for tag,u,v in windows:
            count=((v-u)*L-int(((c>u)&(c<=v)).sum()))*n
            r={key:a[key][:,u*M:v*M].sum(1)/count for key in ['loss','bad']}
            r['move']=a['flags'][:,u:v].mean((1,2))
            if j in (0,2,4):
                order=a['at'][:,u:v].astype(int)
                r['edge']=((np.roll(order,-1,axis=2)-order)%n==(n-1 if j==2 else 1)).mean((1,2))
            rows[name+' '+tag]=r
    for tag in ('early','late'):
        rows['Change '+tag]={k:v-rows['A '+tag][k] for k,v in rows['Return '+tag].items()}
    for row in rows.values():
        for k,z in list(row.items()):
            row['diff '+k]=z-z[0]
    return rows
def main():
    by=[]
    for j in range(2):
        rows=[detail(i) for i in range(j,24,2)]
        by.append({w:{k:np.stack([a[w][k] for a in rows]) for k in r} for w,r in rows[0].items()})
    by.append({w:{key:by[1][w][key]-a for key,a in r0.items()} for w,r0 in by[0].items()})
    z={}
    for name,t in zip(('16','64','growth'),by):
        z[name]={w:{key:[stat(v) for v in arr.T] for key,arr in row.items()} for w,row in t.items()}
        print(name,*NAMES)
        for w in ('A late','B late','Return early','Return late','Text whole','Ink whole','Life whole'):
            for key in z[name][w]:
                if key.startswith('diff'):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
