from score import *

def trace(r,k,t,v):
    b=t//64
    group=r['group'][v,t]
    inputs=[*r['message'][:,t],r['query'][t],r['query'][t],np.empty(0),np.eye(k*3//4)[group]]
    c=r['coeff'][v,b];n=0
    pred=[]
    for x in inputs:
        size=4*(len(x)+1)
        pred.append(np.r_[1,x]@c[n:n+size].reshape(-1,4))
        n+=size
    assert n==len(c)
    if b>=24:pred.append(np.r_[1,inputs[0]]@r['coeff'][v,24,:36].reshape(9,4))
    pred=np.stack(pred);score=pred@r['options'][t].T
    j=r['choice'][v,t,:len(pred)];pay=r['outcomes'][v,t]
    np.testing.assert_array_equal(score.argmax(1),j)
    np.testing.assert_allclose(score.max(1),r['prediction'][v,t,:len(pred)],atol=1e-9)
    np.testing.assert_allclose(pay[j],r['reward'][v,t,:len(pred)])
    return dict(group=int(group),target=r['target'][v,t],pay=pay,pred=pred,score=score,choice=j)
def examples(s,k,d):
    r=read(s,k,d)
    _,m=masks(r)
    def high(w,g):return int(np.argmax(np.where(m[w],g,-np.inf)))
    y=r['reward'][0]
    gap=y[:,0]-y[:,4]
    picks=[('Early · middle first choice',int(np.flatnonzero(m['EarlyFirst'])[m['EarlyFirst'].sum()//2])),
           ('Early · Reuse wins',high('EarlyFirst',gap)),('Early · Raw wins',high('EarlyFirst',-gap)),
           ('Broken · observed',int(1536+np.flatnonzero(r['feedback'][1536:])[0])),
           ('Return · Old wins',high('Immediate',y[:,8]-y[:,0])),
           ('Return · Raw wins',high('BackFirst',-gap))]
    out=[]
    for name,t in picks:
        out.append(dict(label=name,t=t,observed=bool(r['feedback'][t]),number=int(r['feedback'][:t-t%64].sum()),
               visit=int(r['visit'][2048+t]),family=int(r['family'][2048+t]),query=r['query'][t],
               msg=r['message'][:,t],actions=r['options'][t],worlds=[trace(r,k,t,v) for v in range(2)]))
    return out
if __name__=='__main__':
    data={key:[examples(s,k,d) for s in SEEDS] for key,(k,d) in cases.items()}
    (BASE/'examples.json').write_text(json.dumps(data,default=lambda a:a.tolist(),allow_nan=False))
