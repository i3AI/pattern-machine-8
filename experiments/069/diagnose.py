from score import *
from verify import diagnostic_file
def values(s,p,c):
    r=load(s,p,c)
    with np.load(diagnostic_file(s,p,c)) as f:
        out={}
        for i,body in enumerate(['Drift','Ring']):
            actual=r['loss'][i,H+8-G:,0,0].mean()
            alt,known=f['costs'][i].mean(0)
            row=[f['energy'][i].mean(),.16*p,*[(f['orientation'][i]*f[key][i]*f['mean'][i]).mean() for key in ['factual','random']],actual,alt,known,actual-alt,actual-known]
            for k,v in zip(['Effort','Practice','Signal','RandomSignal','Cost','RandomCost','SignCost','RandomSaving','SignSaving'],row):
                out[body+k]=v
        return out
if __name__=='__main__':
    data={}
    for p,c in JOBS:
        records=[values(s,p,c) for s in SEEDS]
        r=data[c+str(p)]={}
        for k in records[0]:
            x=np.array([q[k] for q in records])
            r[k]=dict(raw=x.tolist(),stats=stat(x))
        print(c,p)
        for body in ['Drift','Ring']:
            print(body,*[round(row['stats'][0],4) for k,row in r.items() if k.startswith(body)], np.round(r[body+'RandomSaving']['stats'][:4],4),np.round(r[body+'SignSaving']['stats'][:4],4))
    (BASE/'extra.json').write_text(json.dumps(data,allow_nan=False))
