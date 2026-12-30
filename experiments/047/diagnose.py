"""Post hoc separation of persistent error from deviations, on issued forecasts only."""
from score import *
from verify import replay

def decomposition(case):
    sums=[]
    for j in range(0,20,4):
        signed=np.zeros((4,2,len(METHODS),36))
        items=[load(s,case) for s in SEEDS[j:j+4]]
        def observe(frozen,method,t,res):
            signed[:,int(frozen),METHODS.index(method)]+=res.reshape(4,36,121).sum(2)
        replay(items,case,observe)
        total=np.array([[[a[r+'_'+m+'_loss'][-32:-16].sum() for m in METHODS] for r in MODES] for a in items])
        bias=(signed**2).sum(3)/(16*121)
        assert np.all(total>=bias)
        delta=(bias[:,:,:1]-bias)/total[:,:,:1]
        remaining=1-total/total[:,:,:1]-delta
        sums.append(np.stack([delta,remaining],-1))
    values=np.concatenate(sums,0)
    return dict(values=values.tolist(),mean=values.mean(0).tolist())


if __name__=='__main__':
    for c in ([sys.argv[1]] if len(sys.argv)>1 else CASES):
        d=decomposition(c)
        print(c,np.round(100*np.array(d['mean']),2))
        (BASE/(c+'.json')).write_text(json.dumps(d,allow_nan=False,indent=1)+'\n')
