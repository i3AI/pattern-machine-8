from run import *
import json
INDEX=np.random.default_rng(895).integers(20,size=(20000,20))
def stat(v):
    lo,hi=np.percentile(v[INDEX].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),
                worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def logic(c,select,d,o):
    # Only the first site's contribution can survive averaging against x_0.
    # At every later site only the part multiplying the preceding message remains.
    ends=np.arange(4)*(d+1)
    r=1.
    for j in range(d):
        a=c[:,:,(ends-d+j)%c.shape[-1]]
        y=((a[...,None]>>np.arange(4))&1)*2-1
        if j==0:
            r=(y[...,2]+y[...,3]-y[...,0]-y[...,1])*.25
        else:
            active=select[None,:,j]*((o+np.arange(B)//128)%2)[:,None]
            r=r*((y[...,3]-y[...,2])+(1-2*active)*(y[...,1]-y[...,0]))*.25
    return np.abs(r)
def seed(k,d):
    a=load(k,d)
    end=np.arange(4*(d+1))%(d+1)==0
    measures=[]
    for o in range(2):
        r=logic(a[f'code{o}'],a['select'],d,o)
        loss=a[f'loss{o}'].astype(float)/64
        measures.append(np.stack([loss[:,:,end].mean(2),loss[:,:,~end].mean(2),loss.mean(2),
                                  r.mean(2),(r==1).mean(2)],axis=-1))
    null=a['loss2'][:,:,end].astype(float).mean((1,2))/64
    return np.stack(measures),100*(null[1]-null[0])/null[1]
def summarize():
    out={}
    for d in D:
        a,null=map(np.stack,zip(*(seed(k,d) for k in range(20))))
        out[f'null-{d}']=stat(null)
        print('d',d,'null',*[round(out[f'null-{d}'][s],4) for s in ['mean','lo','hi']])
        for q in range(2):
            v=np.stack([a[:,q^(j%2),:,128*j:128*(j+1)] for j in range(3)],axis=2)
            # seed, method, visit, block, metric
            allm=v.mean((2,3))
            mse=allm[...,0]
            gains=100*(mse[:,6,None]-mse)/mse[:,6,None]
            diff={s:stat(gains[:,0]-gains[:,i]) for i,s in enumerate(NAMES[1:],1)}
            contrast=stat(allm[:,0,3]-allm[:,1,3])
            arm={s:stat(gains[:,i]) for i,s in enumerate(NAMES)}
            parts={}
            for i,g in enumerate(['end','other','whole']):
                w=allm[...,i]
                parts[g]=stat(100*(w[:,6]-w[:,0])/w[:,6])
            win={}
            for scope,sel in [('early',slice(2)),('late',slice(-32,None)),('all',slice(None))]:
                w=v[:,:,:,sel,0].mean(3)
                win[scope]=[stat(100*(w[:,6,j]-w[:,0,j])/w[:,6,j]) for j in range(3)]
            res=dict(mse=allm.mean(0).tolist(),gains=arm,diff=diff,parts=parts,corr=contrast,windows=win,
                     curves=v.mean(0).reshape(len(NAMES),3,16,8,5).mean(3).tolist())
            res['useful']=bool(all(diff[n]['lo']>0 for n in NAMES[1:7]) and arm['Wired']['lo']>0 and
                               contrast['lo']>0 and out[f'null-{d}']['lo']<=0)
            out[f'{d}-{q}']=res
            print(TASKS[q],res['useful'], 'savings',np.round(gains.mean(0),2),'r',np.round(allm[:,:,3].mean(0),3))
            print('lower vs',np.round([diff[n]['lo'] for n in NAMES[1:]],3),'corr',round(contrast['lo'],3),'other',round(parts['other']['mean'],3))
    for q in range(2):
        for s in ('Return','Near','Wired'):
            def val(d):return np.array(out[f'{d}-{q}']['gains'][s]['values'])
            out[f'growth-{q}-{s}']=stat(val(8)-val(2))
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':summarize()
