from run import *
import json
draws=np.random.default_rng(924).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())

def topology(a,i):
    n=cfg(i)[1];t=cut(i)//512
    links=a['links'].astype(int)
    L=links[:,:-1]
    moves=(L!=links[:,1:]).sum(-1)/2/(n//2-1)
    moves[5]=0 # ordered reassignments do not use quartet meetings
    labels=np.concatenate([np.tile(perm(i,j)<n//2,(h-l,1)) for j,(l,h) in enumerate(zip(t,t[1:]))])
    v=np.zeros_like(L);v[:,:,:n]=labels
    for sl in layers(n):
        idx=L[:,:,2*sl.start:2*sl.stop]
        vals=np.take_along_axis(v,idx,axis=-1)
        v[:,:,n+sl.start:n+sl.stop]=vals[:,:,::2]+vals[:,:,1::2]
    purity=v[:,:,2*n-4:2*n-2].max(-1)*2/n
    return moves,purity
def detail(i):
    a=load(i);k,n=cfg(i);t=cut(i)//B;rows={}
    moves,purity=topology(a,i)
    for j,name in enumerate(VISITS+['Life']):
        l,h=(t[j],t[j+1]) if j<len(VISITS) else (0,t[-1])
        windows=[('whole',l,h)]
        if j in CONTROL:windows.extend([('early',l,l+16),('first',l,l+256),('late',h-256,h)])
        for tag,u,v in windows:
            count=(v-u)*B-int(((t>u)&(t<=v)).sum())
            row={}
            for prefix in ('','cut'):
                sensory=a[prefix+'loss'][:,u:v].sum(1)/count/n
                parts={'loss':sensory}
                if j in CONTROL:
                    axes=a[prefix+'axes'][:,u:v].sum(1)/count
                    parts['top']=axes.mean(1)
                    parts['left'],parts['right']=axes.T
                for label,z in parts.items():
                    if prefix:row[prefix+' '+label]=z-row[label][:6]
                    else:row[label]=z;row['diff '+label]=z-z[0]
            row['moves']=moves[:,u//16:v//16].mean(1)
            if j in CONTROL:
                row['purity']=purity[:,u//16:v//16].mean(1)
                row['group']=row['purity']-row['purity'][1]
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
        for w in ('A late','B late','Return early','Return late','Text1 whole','Ink1 whole','Text2 whole','Ink2 whole','Delay late','Intact late','Life whole'):
            for key in z[name][w]:
                if key.startswith(('diff','reuse')):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
