"""Post-score, one-decision interventions. Never update any policy."""
from score import *
def parts(a,q,r,v):
    block=np.arange(N)//B
    coef=r['fast'][v,block,0]
    upper=(q[:,None]@r['slow'][v,block,0])[:,0]
    gain=coef[:,1]+r['sim']*(coef[:,2]+r['sim']*coef[:,3])
    vec=np.stack([a['cue']*coef[:,:1],r['mem']*gain[:,None],upper*coef[:,4:]],1)
    return vec@a['opts'].swapaxes(1,2)
def contrast(s,k,d):
    a,q,r=prepare(s,k,d)
    z=read(s,k,d);w=masks(z)
    np.testing.assert_array_equal(r['digest'],z['digest'])
    out=[]
    for v in range(2):
        p=parts(a,q,z,v);score=p.sum(1)
        np.testing.assert_allclose(score.max(1),z['pred'][v,:,0],atol=1e-9)
        np.testing.assert_array_equal(score.argmax(1),z['choice'][v,:,0])
        y=z['reward'][v,:,0]
        diff=[y-z['pay'][v,np.arange(N),(score-p[:,j]).argmax(1)] for j in (1,2)]
        out.append(np.stack(diff,1))
    return {name:np.stack(out)[:,w[name]].mean(1) for name in ('First','Short','Long','Updated')}
if __name__=='__main__':
    result={}
    for key,(k,d) in cases.items():
        raw=[contrast(s,k,d) for s in SEEDS];result[key]={}
        for name in raw[0]:
            a=np.stack([x[name] for x in raw])
            result[key][name]=dict(raw=a.tolist(),stats=[[stat(x) for x in group.T] for group in a.transpose(1,0,2)])
            print(key,name,np.round(a.mean(0).ravel(),4))
    (BASE/'diagnosis.json').write_text(json.dumps(result,allow_nan=False))
