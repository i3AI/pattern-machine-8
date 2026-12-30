"""Separate full-target linear probes, never used by the online consumer."""
from score import *
MODELS=NAMES[:5]+NAMES[6:8]
def probe(r,k,start):
    g=r['group'][0]
    h=slice(start,start+1024)
    t=np.arange(start+1024,start+1536)
    objs=r['obj']
    t=t[(r['visit'][2048+t]==1)&~np.isin(objs[2048+t],objs[:2048+start+1024])]
    assert len(t)>0
    cost=[]
    for x in [*r['message'],r['query'],np.empty((N,0)),np.eye(k*3//4)[g]]:
        X=np.column_stack([x,np.ones(N)])
        y=r['table'][g[h]]
        w=np.linalg.solve(X[h].T@X[h]+np.eye(X.shape[1]),X[h].T@y)
        j=np.einsum('tak,tk->ta',r['options'][t],X[t]@w).argmax(1)
        cost.append((r['outcomes'][0,t].max(1)-r['outcomes'][0,t,j]).mean())
    return [len(t),*cost]
if __name__=='__main__':
    out={}
    for key,(k,d) in cases.items():
        records=[read(s,k,d) for s in SEEDS]
        out[key]={}
        for name in ['LinkedStart','Back']:
            a=np.array([probe(r,k,spans[name][0]) for r in records])
            gaps={m:stat(a[:,5]-a[:,j+1]) for j,m in enumerate(MODELS)}
            out[key][name]=dict(raw=a.tolist(),means=a.mean(0).tolist(),againstRaw=gaps)
            print(key,name,np.round(a.mean(0),3),np.round(gaps['Reuse'][:3],4),flush=True)
    (BASE/'diagnosis.json').write_text(json.dumps(out,allow_nan=False))
