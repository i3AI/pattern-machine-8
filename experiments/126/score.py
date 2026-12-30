from run import *
import json
draws=np.random.default_rng(928).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min().item(),seed=int(v.argmin()),values=v.tolist())




def lineage(a,t):
    L=a['kind'].shape[1];D=np.arange(L)
    sw=a['strength'][0,:,:L].astype(bool);nb=len(sw)
    g=a['order'][:,:L]
    active=np.empty((nb,L),int);guest=active.copy()
    c=D.copy();v=c+L
    for b in range(nb):
        active[b]=c;guest[b]=v
        c,v=np.where(sw[b],v,c),np.where(sw[b],c,v)[g[b]]
    assert (np.sort(np.column_stack([active,guest]),axis=1)==np.arange(2*L)).all()
    winners=np.where(sw,guest,active)
    last=np.full((nb+1,2*L),-1)
    last[np.arange(nb)[:,None]+1,winners]=np.arange(nb*L).reshape(nb,L)
    np.maximum.accumulate(last,axis=0,out=last)
    prev=last[np.arange(nb)[:,None],guest];when=prev//L;where=prev%L
    kind=np.full((nb,L),3)
    for j in range(4):kind[t[2*j]:t[2*j+1]]=a['kind'][j]
    before=kind[when,where]
    category=np.where(prev<0,3,np.where(where==D,2,np.where((before<3)&((before==2)==(kind==2)),0,1)))
    idx=np.concatenate([np.arange(t[j],t[j+1]-2) for j in (2,4,6)])
    take=sw[idx];gap=idx[:,None]-when[idx]-1
    cat=category[idx]
    age=gap[take&(prev[idx]>=0)]
    usage=np.bincount(winners.ravel(),minlength=2*L)
    dormant=np.array([(last[t[j]]==last[t[j+1]])&(last[t[j]]>=t[j-1]) for j in (1,3,5)])
    change=(a['alternate'][idx+1,:L]-a['trial'][idx+1,:L,0])/128
    assert (change[~take]==0).all()
    masks=[cat==u for u in range(4)]+[(cat==0)&(gap>=1024),cat>=0]
    result={'promote':[(take&m).mean() for m in masks],
            'saving':[(change*m).mean() for m in masks],
            'usage':[dormant.mean(),np.median(age) if len(age) else 0,age.max(initial=0),
                     (usage.sum()**2)/(usage@usage)/(2*L),np.mean(usage==0)]}
    return result,(active,guest,when,np.where(prev>=0,where,-1),np.where(prev>=0,before,-1))

def detail(i):
    with np.load(path(i)) as f:a={k:f[k] for k in ['raw','kind','order','strength','loss','axes','alternate','trial']}
    n=cfg(i)[1];t=cut(i)//B;rows={};kinds=a['kind']
    for j,name in enumerate(VISITS+['Life','Returns']):
        if j<7:l,h=t[j:j+2]
        else:l,h=0,t[-1]
        windows=[('whole',l,h)]
        if j<7:
            windows.extend([('first',l,l+16),('last',h-16,h)])
            if j%2:windows.append(('late',h-256,h))
        for tag,u,v in windows:
            idx=np.arange(u,v) if j!=8 else np.concatenate([np.arange(t[b],t[b+1]) for b in (2,4,6)])
            count=len(idx)*B-np.isin(t[1:]-1,idx).sum()
            cost=a['loss'][:,idx].sum(1)/count
            row={'loss':cost/n,'net':cost[8]-cost,'diff':cost-cost[0]}
            if j in (1,3,5):
                ax=a['axes'][:,idx].sum(1)/count
                row['target']=ax.mean(1)
                row['other']=cost-ax.sum(1)
                for key in ('target','other'):row['diff '+key]=row[key]-row[key][0]
            if j in (0,2,4,6,8):
                if j==8:
                    raw=a['raw'][:,1:].sum(2);kind=kinds[1:];nvis=3
                else:
                    raw=a['raw'][:,j//2:j//2+1,u-l:v-l].sum(2);kind=kinds[j//2:j//2+1];nvis=1
                raw=raw.reshape(12,nvis,-1,4).mean(3)*nvis/count
                for key,mask in [(name0,kind==tp) for tp,name0 in enumerate(DOMAINS)]+[('Bits',kind<2),('All',kind>=0)]:
                    d=raw[:,mask].mean(1)
                    common=raw[:,mask&(np.arange(mask.shape[1])<4)].mean(1)
                    row[key]=d;row['diff '+key]=d-d[0]
                    row['common '+key]=common-common[0]
                np.testing.assert_allclose(row['All'],row['loss'])
                if j==8:row.update(lineage(a,t)[0])
            rows[name+' '+tag]=row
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
        for key,v in z[name]['Returns whole'].items():
            if key.startswith(('diff ','accept ')):print(key,*[round(a['mean'],6) for a in v])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
