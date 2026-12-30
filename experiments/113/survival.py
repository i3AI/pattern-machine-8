"""Registered test. Entry into a directed adjacency and its survival."""
from score import *
def diagnostic(a,i,j):
    n=cfg(i)[1];u=cut(i)[j];o=a['at'][:,u:u+128].astype(int)
    good=(np.roll(o,-1,axis=2)-o)%n==(n-1 if j else 1)
    same=(o[:,1:]==o[:,:-1])
    stay=same & np.roll(same,-1,axis=2)
    # Require that the ordered pair is new to this bond at this meeting,
    # and leave 16 further meetings for every event counted.
    start=~stay[:,:111]
    hold=np.ones_like(start);rows=[]
    for d in range(16):
        hold&=stay[:,1+d:112+d]
        if d in (0,3,15):
            rows.append(np.stack([(hold&start&mask).sum((1,2)) for mask in (good[:,1:112],~good[:,1:112])],1))
    den=np.stack([(start&mask).sum((1,2)) for mask in (good[:,1:112],~good[:,1:112])],1)
    return np.stack([den]+rows,2)
def release(a,i):
    at=a['at'].astype(int);n=at.shape[2]
    base=at[:,127];good=(np.roll(base,-1,axis=1)-base)%n==1
    def left(t):
        same=at[:,t]==base
        return (good&same&np.roll(same,-1,axis=1)).sum(1)
    c=cut(i)
    return np.stack([good.sum(1),left(c[2]),left(c[3]-1)],1)
def ratio(u):
    return np.divide(u[...,1:],u[...,:1],out=np.full(u[...,1:].shape,np.nan),where=u[...,:1]>0)
def entry(u):
    total=u.sum(0)
    rate=ratio(total);boot=ratio(u[draws].sum(1))
    diff=boot[:,0:1]-boot
    intervals=lambda w:np.stack([np.nanpercentile(v,[2.5,97.5],axis=0) if np.isfinite(v).any() else np.full((2,v.shape[-1]),np.nan) for v in w.transpose(1,0,2)])
    return {name:dict(worlds=u[:,m].tolist(),total=total[m].tolist(),rate=rate[m].tolist(),ci=lo.tolist(),
              difference=(rate[0]-rate[m]).tolist(),paired=delta.tolist(),
              undefined=int(np.isnan(boot[:,m,0]).sum()),pairedUndefined=int(np.isnan(diff[:,m,0]).sum()))
            for m,(name,lo,delta) in enumerate(zip(NAMES,intervals(boot),intervals(diff)))}
def probes(u):
    rows={}
    for m in range(2):
        a=u[:,m]
        for j,label in enumerate(['A','B','Together']):
            v=a[:,4*j:4*j+4] if j<2 else a
            z=dict(zip(KEYS,v.transpose(2,0,1)))
            out={k:stat(c.mean(1)) for k,c in z.items()}
            for key in ('outcome','error'):
                e=z[key]-z['exact']
                out[key+' bias']=stat(e.mean(1))
                out[key+' mae']=stat(abs(e).mean(1))
                valid=(z[key]!=0)&(z['exact']!=0)
                agree=(z[key]*z['exact']>0)
                out[key+' eligible']=valid.sum(1).tolist()
                out[key+' agreement']=stat(agree.sum(1)/valid.sum(1)) if valid.any(1).all() else None
            out['mae saved']=stat((abs(z['error']-z['exact'])-abs(z['outcome']-z['exact'])).mean(1))
            out['energy absolute']=stat(abs(z['energy']).mean(1))
            out['tangent absolute']=stat(abs(z['tangent']).mean(1))
            out['energy error']=stat(abs(z['tangent']-z['energy']).mean(1))
            rows[NAMES[m]+' '+label]=out
    return rows
def main():
    result={}
    for h,n in enumerate(['16','64']):
        z=result[n]={}
        ids=range(h,24,2)
        v=[load(i) for i in ids]
        for j in (0,2):
            q=np.stack([diagnostic(a,i,j) for a,i in zip(v,ids)])
            for b,key in enumerate([' correct',' other']):z[VISITS[j]+key]=entry(q[:,:,b])
        z['release']=entry(np.stack([release(a,i) for a,i in zip(v,ids)]))
        z['probes']=probes(np.stack([a['probes'] for a in v]))
    (BASE/'survival.json').write_text(json.dumps(result,separators=(',',':')).replace('NaN','null')+'\n')
if __name__=='__main__':main()
