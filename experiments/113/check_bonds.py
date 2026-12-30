"""Check entry times and denominators using run lengths of consecutive pairs."""
from run import *
import json
def counts(i):
    a=load(i)['at'].astype(int);n=cfg(i)[1]
    result={}
    for j in (0,2):
        start=cut(i)[j];o=a[:,start:start+128]
        code=o*n+np.roll(o,-1,axis=2)
        lengths=np.ones(code.shape,dtype=int)
        for t in range(126,-1,-1):
            lengths[:,t]+=(code[:,t]==code[:,t+1])*lengths[:,t+1]
        changes=code[:,1:112]!=code[:,:111]
        correct=(code[:,1:112]%n)==((code[:,1:112]//n+(1 if j==0 else -1))%n)
        for key,mask in [(' correct',correct),(' other',~correct)]:
            result[VISITS[j]+key]=np.stack([np.sum(changes&mask&(lengths[:,1:112]>d),axis=(1,2)) for d in (0,1,4,16)],axis=1)
    return result
if __name__=='__main__':
    data=json.loads((BASE/'survival.json').read_text())
    ix=np.random.default_rng(923).choice(12,(20000,12))
    for j,n in enumerate(['16','64']):
        group=[counts(i) for i in range(j,24,2)]
        for key in group[0]:
            arr=np.stack([row[key] for row in group])
            pooled=arr[ix].sum(1)
            for m,name in enumerate(NAMES):
                v=data[n][key][name]
                np.testing.assert_array_equal(arr[:,m],v['worlds'])
                both=(pooled[:,0,0]>0)&(pooled[:,m,0]>0)
                assert int((~both).sum())==v['pairedUndefined']
                if not both.any():continue
                rate=lambda k:pooled[both,k,1:]/pooled[both,k,:1]
                np.testing.assert_allclose(np.percentile(rate(0)-rate(m),[2.5,97.5],axis=0),v['paired'])
    print('Independent duration denominators and paired intervals passed')
