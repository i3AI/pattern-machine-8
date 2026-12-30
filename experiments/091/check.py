from score import *
from repair import destination
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
draw=np.random.default_rng(891).choice(16,(20000,16))
def interval(x):
    return [x.mean(),*np.quantile(x[draw].mean(1),[.025,.975]),int(sum(x>0)),np.median(x),x.min(),int(89100+np.argmin(x))]
def check_all():
    Z=json.loads((BASE/'summary.json').read_text())
    diag={}
    for j,label in enumerate(labels):
        row=Z[label];d=[]
        for k,schedule in enumerate(schedules):
            v=group(2*j+k)
            q=row[schedule]
            assert v['goal'].shape==(16,10,6)
            for metric in q:
                a=v['spread' if metric=='disagreement' else metric]
                eq(q[metric]['line'],(a/v['power'] if metric=='disagreement' else a).mean(0))
                ticks=np.arange(4096-128*a.shape[1],4096,128)
                for window,(l,r) in dict(Before=(1024,1536),All=(1536,4096),Changed=(2816,4096),Late=(3456,4096),Early=(2816,2944)).items():
                    keep=(ticks>=l)&(ticks<r)
                    if not keep.any():continue
                    x=a[:,keep].sum(1)/keep.sum()
                    if metric=='disagreement':x/=v['power'][:,keep].mean(1)
                    c=q[metric][window];eq(x,c['raw']);eq(x.mean(0),c['mean'])
                    for key,stats in c.items():
                        if key in ('mean','raw'):continue
                        m,n=map(NAMES.index,key.split('_'))
                        eq(interval(x[:,n]-x[:,m]),stats)
            d.append(v['cost'][:,22:].mean(1))
        for a,b,entry in zip(d[0].T,d[1].T,row['contrast']):eq(interval((d[0][:,12]-a)-(d[1][:,12]-b)),entry)
        with_files=[]
        for i in range(8*j+4,8*j+8):
            with np.load(destination(i)) as f:
                eq(f['cost'][:,:,2].reshape(4,5,128).mean(-1),data(i)['cost'][:,27:,0])
                eq(f['effect'][:,:,2].reshape(4,5,128).mean(-1),data(i)['effect'][:,27:,0])
                np.testing.assert_allclose(((f['y']-f['goal'][:,:,None])**2).mean(-1),f['cost'],atol=1e-6)
                with_files.append([f['cost'].mean(1),f['effect'].mean(1)])
        a,e=[np.concatenate(v) for v in zip(*with_files)]
        idle=v['cost'][:,27:,12].mean(1)
        stats=dict(raw=a.tolist(),mean=a.mean(0).tolist(),effects=e.tolist(),effect_mean=e.mean(0).tolist())
        for name,value in [('Identity',a[:,2]),('Shift',a[:,1]),('Idle',idle),('EffectIdentity',e[:,2]),('EffectShift',e[:,1])]:
            x=value-(e if name.startswith('Effect') else a)[:,0]
            stats[name]=interval(x);eq(stats[name],stat(x))
        diag[label]=stats
        print(label,np.round(a.mean(0),4),np.round(e.mean(0),4),np.round(stats['Idle'][:3],4),np.round(stats['Shift'][:3],4))
    (BASE/'diagnosis.json').write_text(json.dumps(diag,allow_nan=False))
if __name__=='__main__':check_all()
