from run import *
import json
draws=np.random.default_rng(924).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())


from precheck import groups_all
def cost(a,i):
    t=cut(i)//B
    pr=a['products'].copy();pr[t[1:]-1]-=a['crossing']
    g=a['gains']
    benefit=2*g*pr[:,None,:,0]-g*g*pr[:,None,:,1]
    np.testing.assert_allclose(benefit.sum(2).T,a['loss'][6]-a['loss'][:6],atol=1e-8,rtol=1e-10)
    return benefit
def detail(i):
    a=load(i);k,n=cfg(i);t=cut(i)//B;rows={}
    benefit=cost(a,i)
    for j,name in enumerate(VISITS+['Life']):
        l,h=(t[j],t[j+1]) if j<len(VISITS) else (0,t[-1])
        windows=[('whole',l,h)]
        if j in CONTROL+(10,11):windows.extend([('early',l,l+16),('first',l,l+256),('late',h-256,h)])
        for tag,u,v in windows:
            count=(v-u)*B-int(((t>u)&(t<=v)).sum())
            sensory=a['loss'][:,u:v].sum(1)/count
            row={'loss':sensory/n,'net':sensory[6]-sensory,'diff':sensory-sensory[0]}
            gains=a['gains'][u:v].mean(0)
            for level,s in enumerate(groups_all(n)):
                key='root' if s.stop==n//2-1 else str(level+1)
                row['gain '+key]=gains[:,s].mean(1)
                row['remove '+key]=benefit[u:v,:,s].sum((0,2))/count
            if j in (10,11):
                g=gains[:,:n//4]
                row['active']=g[:,active(i,j)].mean(1)
                row['inactive']=g[:,~active(i,j)].mean(1)
                row['select']=row['active']-row['inactive']
            if j in CONTROL:
                axes=a['axes'][:,u:v].sum(1)/count
                row['top']=axes[:,:4 if j==9 else 2].mean(1)
                row['diff top']=row['top']-row['top'][0]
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
        for w in ('A late','B late','Return early','Return late','Text1 whole','Ink1 whole','Text2 whole','Ink2 whole','Delay late','Intact late','Over late','Patch late','Switch late','Again late','Life whole'):
            for key in z[name][w]:
                if key not in ('gain 1','gain root','remove root','remove 1','loss','top','net','active','inactive'):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
