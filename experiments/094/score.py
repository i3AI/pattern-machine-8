from run import *
import json
BOOT=np.random.default_rng(894).integers(12,size=(20000,12))
def stat(a):
    lo,hi=np.percentile(a[BOOT].mean(1),[2.5,97.5])
    return dict(mean=a.mean(),lo=lo,hi=hi,median=np.median(a),wins=int(sum(a>0)),worst=a.min(),slice=int(a.argmin()),values=a.tolist())
def per_slice(a,d):
    curves=[]
    for o in (0,1):
        v=np.stack([a[f'loss{o}'][:,j*L:(j+1)*L-1] for j in (o^d,2+(o^d))],axis=1)
        curves.append(v)
    errs=np.stack(curves).astype(float) # order,method,visit,time,individual/ensemble
    avg=errs.mean((0,2,3))
    solo=a[f'solo{d}'][L:,0].astype(float)
    window={'early':slice(128),'late':slice(-512,None),'all':slice(None)}
    transfer={w:100*(1-errs[:,0,1,s,0].mean()/solo[s].mean()) for w,s in window.items()}
    cuts=np.arange(0,L,256)
    curve=np.add.reduceat(errs[...,0].mean(0),cuts,axis=-1)/np.diff(np.r_[cuts,L-1])
    return avg,curve,transfer,errs[:,:,:,:,0].mean(-1)
def score():
    result={}
    for n in SIZES:
        data=[load(k,n) for k in range(12)]
        for d in (0,1):
            a,curves,r,by=zip(*(per_slice(x,d) for x in data))
            a=np.array(a)
            ties=np.array([np.bincount(x['edge'].ravel(),minlength=n)==0 for x in data])
            logs=np.stack([[x[f'log{o}'].reshape(4,128,n,5)[[d^o,2+(d^o)]] for o in range(2)] for x in data]).astype(float)
            code=logs[...,:3]
            init=np.stack([x['log0'][0,:,:3] for x in data]).astype(float)
            delta=np.linalg.norm(code-init[:,None,None,None],axis=-1)
            credit=logs[...,3]/(logs[...,4]+1e-12)
            u=dict(mse=a.mean(0).tolist(),curve=np.mean(curves,axis=0).tolist(),orders=np.array(by).mean(0).tolist(),
                   return_vs_solo={w:stat(np.array([v[w] for v in r])) for w in r[0]},
                   drift=delta.mean(),end_drift=delta[:,:,:,-1].mean(),spread=code.std(-2).mean((0,1,2,3)).tolist(),
                   coeff=code.mean((0,1,2,4)).tolist(),step=np.abs(credit).mean(),unheard=ties.mean())
            for j,test in enumerate(['individual','ensemble']):
                u[test]={s:stat(100*(1-a[:,0,j]/a[:,i,j])) for i,s in enumerate(NAMES[1:],1)}
            result[f'{n}-{d}']=u
            print(n,DOM[d],*['%s %.3f [%.3f,%.3f]'%(s,v['mean'],v['lo'],v['hi']) for s,v in u['individual'].items()])
            print('return vs solo',[(w,round(v['mean'],3)) for w,v in u['return_vs_solo'].items()])
    for d in range(2):
        for key in ['individual','ensemble']:
            def get(n):return np.array(result[f'{n}-{d}'][key]['Fixed']['values'])
            g=stat(get(128)-get(8))
            result[f'grow-{key}-{d}']=g
            print('scale',DOM[d],key,*[round(g[z],3) for z in ('mean','lo','hi')])
    (BASE/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':score()
