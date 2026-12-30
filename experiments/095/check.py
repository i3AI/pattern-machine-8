from audit import *
boot=np.random.default_rng(895).choice(20,(20000,20),replace=True)
z=json.loads((BASE/'summary.json').read_text())
r=json.loads((BASE/'diagnosis.json').read_text())
def checkstat(s,v):
    same(s['values'],v)
    same([s[k] for k in ('mean','lo','hi','median','wins','worst','seed')],
         [v.mean(),*np.quantile(v[boot].mean(1),[.025,.975]),np.quantile(v,.5),(v>0).sum(),v.min(),v.argmin()])
def checkall(t):
    if isinstance(t,dict) and 'values' in t:checkstat(t,np.array(t['values']))
    elif isinstance(t,dict):
        for s in t.values():checkall(s)
checkall(z);checkall(r)
for d in D:
    a=[load(k,d) for k in range(20)]
    end=np.arange(0,4*(d+1),d+1)
    other=np.setdiff1d(np.arange(4*(d+1)),end)
    null=np.stack([v['loss2'] for v in a]).astype(float)[:,:,:,end].mean((2,3))
    checkstat(z[f'null-{d}'],100-100*null[:,0]/null[:,1])
    for q in range(2):
        entry=z[f'{d}-{q}']
        visits=[]
        for j in range(3):
            o=(q+j)%2
            visits.append(np.stack([v[f'loss{o}'][:,128*j:128*j+128] for v in a]))
        loss=np.stack(visits,2).astype(float)/64
        for lab,i in [('end',end),('other',other),('whole',np.arange(4*(d+1)))]:
            e=loss[...,i].mean((2,3,4))
            checkstat(entry['parts'][lab],100-100*e[:,0]/e[:,6])
            same(np.array(entry['mse'])[:,['end','other','whole'].index(lab)],e.mean(0))
        e=loss[...,end].mean(-1)
        same(e.reshape(20,9,3,16,8).mean((0,4)),np.array(entry['curves'])[...,0])
        for lab,sl in [('all',slice(None)),('early',slice(2)),('late',slice(96,128))]:
            u=e[:,:,:,sl].mean(3)
            for j in range(3):checkstat(entry['windows'][lab][j],100-100*u[:,0,j]/u[:,6,j])
        mse=e.mean((2,3))
        for i,name in enumerate(NAMES):
            checkstat(entry['gains'][name],100-100*mse[:,i]/mse[:,6])
            if i:checkstat(entry['diff'][name],100*(mse[:,i]-mse[:,0])/mse[:,6])
        assert entry['useful']==(d<8)
        g=np.array(entry['mse'])
        same(g[0,3],r[f'{d}-{q}-all']['corr']['mean'])
        same(g[8,4],1)
print('Reconstructed endpoints, nonendpoints, full population, visit windows, null, comparisons and bootstrap statistics')
