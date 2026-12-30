from run import *
import json
draws=np.random.default_rng(926).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min().item(),seed=int(v.argmin()),values=v.tolist())



def contexts(a,i,j):
    # Dimension order method, frame, half 0 / half 1 / top.
    u,v=cut(i)[j:j+2]//B
    s=a['states'][:,u:v].reshape(5,-1,16,3)
    s=s-s.mean(2,keepdims=True)
    f=signs(i,j).reshape(-1,16,32,2).mean(2)
    f=f-f.mean(1,keepdims=True)
    def corr(s,z):
        num=np.abs((s*z).sum(2))
        den=np.sqrt((s*s).sum(2)*(z*z).sum(2))
        return np.where((z*z).sum(2)==0,np.nan,num/np.where(den>0,den,1))
    h=corr(s[:,:,:,:2],f[None])
    r=corr(s[:,:,:,2:],f[None])
    return h,r
def detail(i):
    a=load(i);k,n=cfg(i);t=cut(i)//B;rows={}

    for j,name in enumerate(VISITS+['Life']):
        l,h=(t[j],t[j+1]) if j<len(VISITS) else (0,t[-1])
        windows=[('whole',l,h)]
        if j in CHANGES:half,top=contexts(a,i,j)
        if j in CONTROL+(10,11):windows.extend([('early',l,l+16),('first',l,l+256),('late',h-256,h)])
        for tag,u,v in windows:
            count=(v-u)*B-int(((t>u)&(t<=v)).sum())
            cost=a['loss'][:,u:v].sum(1)/count
            row={'loss':cost/n,'net':cost[6]-cost,'diff':cost-cost[0]}
            if 18<=j<23:
                r=a['retained'][:,u//16:v//16].mean(1)
                row['input']=r[:,0];row['target']=r[:,1]
                if j in CHANGES:
                    for name0,f in [('half',half),('root',top)]:
                        seg=f[:,(u-l)//16:(v-l)//16]
                        count0=np.isfinite(seg).sum((1,2))
                        row[name0+' count']=count0
                        if tag in ('whole','late','first') and count0.min()>0:
                            row[name0+' corr']=np.nansum(seg,(1,2))/count0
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
        by.append({w:{k:np.stack([a[w][k] for a in rows]) for k in r if all(k in a[w] for a in rows)} for w,r in rows[0].items()})
    by.append({w:{key:by[2][w][key]-a for key,a in r0.items() if key in by[2][w]} for w,r0 in by[0].items()})
    z={}
    for name,t in zip(('8','32','128','growth'),by):
        z[name]={w:{key:[stat(v) for v in arr.T] for key,arr in row.items()} for w,row in t.items()}
        print(name,*NAMES)
        for w in ('A late','B late','Return early','Return late','Text1 whole','Ink1 whole','Text2 whole','Ink2 whole','Delay late','Intact late','Over late','Patch late','Switch late','Again late','Both late','Reverse early','Reverse late','Shared late','Separate late','Opposed late','Reacquire late','Vanish late','Move late','Halves late','Diverge late','Life whole'):
            for key in z[name][w]:
                if key not in ('top','net','diff','half corr','root corr','input','target'):continue
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
