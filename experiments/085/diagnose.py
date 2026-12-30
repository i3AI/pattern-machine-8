"""Exploratory replay with the same readout and changed slow teaching descriptions."""
from score import *
from pm8.reconsider import code
def diagnose(s,k,d):
    r=read(s,k,d)
    a,q,l,comp,desc=prepare(s,k,d)
    truth,x,y,e,j=sensing(s,k,a,l)
    u,_,sensor,*_=old.base.experience(a)
    g=statistics(u[None],sensor[None])[0]
    t=12*np.arange(1,N+1)
    center=encode(g,np.maximum(t-16,0),np.minimum(t+16,T))
    z=desc[1].copy()
    for b,states in enumerate(desc[4]):
        sl=slice(64*b,64*b+64)
        for i in [0,1]:z[i,sl]=code(center[sl],states[i])
    readcode=desc[0].copy()
    readcode[2]=z[2]=desc[0][1]
    logs,w,_=simulate((readcode,z),a['cue'],l['mem'],l['sim'],a['opts'],y,x[0],e,j)
    for label in ('choice','port','pred'):
        for idx in range(3,10):np.testing.assert_array_equal(logs[label][idx],r[label][0,idx])
    np.savez_compressed(BASE/'diagnostic'/path(s,k,d).name,choice=logs['choice'][:3],pred=logs['pred'][:3],
        port=logs['port'][:3],weights=w[:,:3],target=z[:3],center=center)
def merge():
    doc={}
    for key,(k,d) in cases.items():
        rows=[]
        for s in SEEDS:
            r=read(s,k,d)
            with np.load(BASE/'diagnostic'/path(s,k,d).name) as v:
                j=np.vstack([r['choice'][0,[0,1,3]],v['choice']])
            payoff=r['reward'][np.arange(N),j]
            rows.append({w:payoff[:,m].mean(-1) for w,m in masks(r).items() if w in ('Life','First','Updated')})
        doc[key]={}
        for w in rows[0]:
            v=np.stack([u[w] for u in rows])
            pairs={'PartCenter':(0,3),'WholeCenter':(1,4),'WholeNow':(1,5),'CenterPartNow':(3,2),'CenterWholeNow':(4,5)}
            doc[key][w]=dict(raw=v.tolist(),means=v.mean(0).tolist(),**{n:stat(v[:,i]-v[:,j]) for n,(i,j) in pairs.items()})
            print(key,w,[np.round(doc[key][w][n][:3],4).tolist() for n in pairs])
    (BASE/'diagnosis.json').write_text(json.dumps(doc,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:diagnose(*job(int(sys.argv[1])))
    else:merge()
