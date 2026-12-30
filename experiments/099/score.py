from run import *
import json
boot=np.random.default_rng(899).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,)
    l,h=np.quantile(v[boot].mean(1),[.025,.975])
    return dict(mean=v.mean(),lo=l,hi=h,median=np.median(v),wins=int(sum(v>0)),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def field(m):
    return dict(mse=m.mean(0).tolist(),diff=[stat(v-m[:,0]) for v in m.T],gain=[stat(m[:,8]-v) for v in m.T])
def visits(o,label):
    if label in ('2','6'):return [j for j in (0,2,4) if delay(o,j)==int(label)]
    return {'Text':[1 if o==0 else 3],'Ink':[3 if o==0 else 1],'Start':[0],'Switch':[2],'Return':[4],
            'Short':[0,2,4],'Ring':[0,2,4],'Controlled':[0,2,4]}[label]
def make():
    assert len(list((BASE/'runs').glob('*.npz')))==48
    r=[load(i) for i in range(48)]
    def stack(key):
        return np.stack([a[key] for a in r]).reshape(12,2,2,*r[0][key].shape)
    l=stack('loss');e=stack('wrong');f=stack('flip').astype(float)
    c=np.full(NB,B);c[CUT[1:]-1]-=1
    z={}
    for d in [4,8]:
        i=d//4-1
        for label in ('2','6','Start','Switch','Return','Short','Ring','Text','Ink','Controlled'):
            key=str(d)+'-'+label
            j=6 if label=='Short' else 0
            scores=[];hits=[];effects=[]
            for o in (0,1):
                ix=visits(o,label)
                def sample(a):
                    return np.mean([a[:,i,o,:,CUT[v]:CUT[v+1]] for v in ix],0)
                m=sample(l)
                scores.append(m.mean(-1) if label in ('Ring','Text','Ink') else m[:,:,:,j])
                hits.append(sample(e)[:,:,:,int(j==6)])
                if label in ('2','6'):
                    effects.append(sample(f)[:,:,-32:].mean(2))
            a=np.mean(scores,0)
            counts=c[CUT[ix[0]]:CUT[ix[0]+1]]
            g=z[key]={}
            g['curve']=(a.mean(0)/counts).reshape(10,16,-1).mean(2).tolist()
            for name,sel in [('first',slice(1)),('early',slice(1,8)),('late',slice(-32,None)),('all',slice(None))]:
                h=field(a[:,:,sel].sum(2)/counts[sel].sum())
                if label not in ('Ring','Text','Ink'):
                    h['error']=(np.mean(hits,0)[:,:,sel].sum(2)/counts[sel].sum()).mean(0).tolist()
                g[name]=h
            if effects:
                w=int(label)
                b=np.mean(effects,0)
                g['effect']=b.mean(0).tolist()
                s=b[:,0,0]
                g['timing']=[stat(v) for v in [s[:,w,1]-s[:,8-w,1],s[:,w,1]-b[:,0,1,w,1],
                    s[:,w,0]-np.delete(s[:,:,0],w,axis=1).max(1)]]
                g['peaks']=np.argmax(s[:,:,0],1).tolist()
                g['tests']=[bool(g['late']['diff'][j]['lo']>0) for j in (6,5,4,3,8)]+[bool(v['lo']>0) for v in g['timing']]+[bool(g['late']['gain'][9]['lo']>0)]
    def diff(d,key,w,idx):return np.array(z[f'{d}-{key}'][w]['diff'][idx]['values'])
    z['growth']=[stat(diff(8,w,'late',8)-diff(4,w,'late',8)) for w in ('2','6')]
    z['retrieval']=[stat((diff(4,'Return','early',m)+diff(8,'Return','early',m))/2) for m in [1,2]]
    changes=[]
    for u in stack('stats').reshape(48,3,NB,4).transpose(1,0,2,3):
        mask=u[:,:,3]>0
        next_block=np.roll(u[:,:,2],-1,axis=1)
        eligible=mask.copy();eligible[:,-1]=False
        changes.append(dict(choices=int(u[:,:,3].sum()),blocks=int(mask.sum()),estimated=u[:,:,0][mask].mean(),
                        actual=u[:,:,1][mask].mean(),future=next_block[eligible].mean(),eligible=int(eligible.sum()),
                        conflict=int((u[:,:,1][mask]<0).sum()),harm=int((next_block[eligible]<0).sum())))
    z['changes']=changes
    return z
if __name__=='__main__':
    z=make()
    (BASE/'summary.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    def ci(v):return [round(v[k],4) for k in ['mean','lo','hi']]
    for d in ('4','8'):
        for label in ('2','6','Short','Return','Ring','Text','Ink'):
            g=z[d+'-'+label]
            h=g['late' if label in ('2','6','Short') else 'early' if label=='Return' else 'all']
            print(d,label,np.round(h['mse'],4),ci(h['diff'][8]))
            if 'effect' in g:print(g['tests'],g['peaks'],[ci(v) for v in g['timing']],np.round(np.array(g['effect'])[0,0,:,0],3))
    for tag in ('growth','retrieval'):print(tag,[ci(v) for v in z[tag]])
    print(z['changes'])
