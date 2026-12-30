from run import *
import json
draws=np.random.default_rng(927).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min().item(),seed=int(v.argmin()),values=v.tolist())




def detail(i):
    with np.load(path(i)) as f:a={k:f[k] for k in ['raw','kind','order','strength','loss','axes']}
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
                raw=a['raw'][:,1:].sum((1,2)) if j==8 else a['raw'][:,j//2,u-l:v-l].sum(1)
                raw=raw.reshape(12,-1,4).mean(2)/count
                for key,mask in [(name0,kinds==tp) for tp,name0 in enumerate(DOMAINS)]+[('All',kinds>=0)]:
                    d=raw[:,mask].mean(1)
                    common=raw[:,mask&(np.arange(len(mask))<4)].mean(1)
                    row[key]=d;row['diff '+key]=d-d[0]
                    row['common '+key]=common-common[0]
                np.testing.assert_allclose(row['All'],row['loss'])
                if tag=='whole':
                    sh=a['order'][idx,:n//4];g=a['strength'][0,idx,:n//4]
                    matches=(kinds[sh]==2)==(kinds==2)
                    for tp,what in enumerate(DOMAINS+['All']):
                        sel=kinds==tp if tp<3 else kinds>=0
                        yes=g[matches&sel];no=g[(~matches)&sel]
                        row['accept '+what]=[yes.mean(),no.mean(),yes.mean()-no.mean()]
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
