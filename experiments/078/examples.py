"""Selected decision traces for the offline viewer, one common timeline per pair."""
from score import *
def example(a,q,r,t,v):
    b=t//64
    addresses=np.eye(36)[r['labels'][t,:3]]
    code=np.vstack([q[t],addresses,q[t],addresses[0]])
    f=r['fast'][v,b];w=r['slow'][v,b]
    coeff=np.vstack([f,f[:2],r['fast'][v,32,:2]])
    pred=np.zeros((12,8))
    pred[:6]=np.einsum('ni,nij->nj',code,w)
    pred[8]=q[t-64]@w[0];pred[9]=w[1,r['labels'][t-64,0]]
    pred[10:]=np.einsum('ni,nij->nj',code[:2],r['slow'][v,32,:2])
    sim=r['sim'][t]
    gain=coeff[:,1:4]@np.array([1,sim,sim*sim]);gain[[4,5,7]]=0
    opts=a['opts'][t]
    scores=np.stack([coeff[:,:1]*(opts@a['cue'][t]),gain[:,None]*(opts@r['mem'][t]),
                     (pred@opts.T)*coeff[:,4:5]],1)
    y=r['pay'][v,t];c=r['choice'][v,t]
    np.testing.assert_array_equal(scores.sum(1).argmax(1),c)
    np.testing.assert_allclose(scores.sum(1).max(1),r['pred'][v,t],atol=1e-10)
    np.testing.assert_allclose(y[c],r['reward'][v,t])
    return dict(parts=scores,upper=pred,actual=y,choice=c)
def examples(s,k,d):
    a,q,_=prepare(s,k,d);r=read(s,k,d);m=masks(r)
    y=r['reward'][0]
    def high(w,g):return int(np.argmax(np.where(m[w],g,-np.inf)))
    def typical(w):return np.flatnonzero(m[w])[int(m[w].sum()//2)]
    rows=[('First · middle example',typical('First')),('First · transfer helps',high('First',y[:,0]-y[:,6])),
          ('First · transfer hurts',high('First',y[:,6]-y[:,0])),
          ('First · cue wins',high('First',y[:,7]-y[:,0])),
          ('Later · episode helps',high('Updated',y[:,0]-y[:,4])),('Later · middle example',typical('Updated'))]
    out=[]
    for label,t in rows:
        e=np.r_[0,r['cuts']];j=r['win'][t]
        out.append(dict(t=int(t),label=label,ticks=int((t+1)*12-np.r_[0,r['ends']][r['cur'][t]]),
            family=int(r['family'][t]),visit=int(r['visit'][t]),slot=int(r['labels'][t,0]),cue=a['cue'][t],mem=r['mem'][t],
            match=e[j-1:j+1] if j else [],sim=float(r['sim'][t]),query=q[t],actions=a['opts'][t],
            worlds=[example(a,q,r,t,v) for v in range(2)]))
    return out
if __name__=='__main__':
    data={key:[examples(s,k,d) for s in SEEDS] for key,(k,d) in cases.items()}
    (BASE/'examples.json').write_text(json.dumps(data,default=lambda a:a.tolist(),allow_nan=False))
