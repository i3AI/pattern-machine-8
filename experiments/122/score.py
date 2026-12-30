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
    ordered=contributions(a,i)
    for j,name in enumerate(VISITS+['Life']):
        l,h=(t[j],t[j+1]) if j<len(VISITS) else (0,t[-1])
        windows=[('whole',l,h)]
        if j in CONTROL+(10,11):windows.extend([('early',l,l+16),('first',l,l+256),('late',h-256,h)])
        for tag,u,v in windows:
            count=(v-u)*B-int(((t>u)&(t<=v)).sum())
            cost=a['loss'][:,u:v].sum(1)/count
            row={'loss':cost/n,'net':cost[6]-cost,'diff':cost-cost[0]}
            for m,s in enumerate(layers(n)):
                key='root' if s.stop==n//2-1 else str(m+1)
                row['gain '+key]=[a['gains'][u:v,s].mean()]
                row['term '+key]=[ordered[u:v,m].sum()/count]
                row['cut '+key]=[ordered[u:v,m:].sum()/count]
            if j in CONTROL:
                axes=a['axes'][:,u:v].sum(1)/count
                k=4 if j==9 else 2
                row['top']=axes[:,:k].mean(1)
                row['diff top']=row['top']-row['top'][0]
                row['complement']=cost-k*row['top']
                row['diff complement']=row['complement']-row['complement'][0]
                if j==9:
                    row['old']=axes[:,:2].mean(1)
                    row['new']=axes[:,2:].mean(1)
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
        for w in ('A late','B late','Return early','Return late','Text1 whole','Ink1 whole','Text2 whole','Ink2 whole','Delay late','Intact late','Over late','Patch late','Switch late','Again late','Both late','Reverse early','Reverse late','Life whole'):
            for key in z[name][w]:
                if key not in ('top','net','diff'):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
