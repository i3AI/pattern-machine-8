from run import *
import json
boot=np.random.default_rng(910).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,)
    l,h=np.quantile(v[boot].mean(1),[.025,.975])
    return dict(mean=v.mean(),lo=l,hi=h,median=np.median(v),wins=int(sum(v>0)),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def field(m):
    return dict(mse=m.mean(0).tolist(),diff=[stat(v-m[:,0]) for v in m.T],gain=[stat(m[:,8]-v) for v in m.T])
from itertools import product
X,Y,C=np.array(list(product([-1.,1.],repeat=3))).T
terms=np.array([X*C,Y*C]).T
def interactions(a):
    # Signed by generator polarity before averaging over replays.
    coef=a['table']@terms*a['pol'][0]/8
    strength=(coef[:,:,0]-coef[:,:,1])/2
    benefit=1.6*strength-(coef**2).sum(2)
    return np.stack([strength,benefit],-1).reshape(9,-1,2,128,2).mean((1,3))
def visits(o,label):
    if label in ('Together','Staggered'):return [j for j in (0,2,4) if sim(o,j)==(label=='Together')]
    return {'Text':[1 if o==0 else 3],'Ink':[3 if o==0 else 1],'Start':[0],'Switch':[2],'Return':[4],
            'Short':[0,2,4],'Ring':[0,2,4]}[label]
def make():
    assert len(list((BASE/'runs').glob('*.npz')))==48
    r=[load(i) for i in range(48)]
    def stack(key):
        return np.stack([a[key] for a in r]).reshape(12,2,2,*r[0][key].shape)
    l=stack('loss');e=stack('wrong')
    c=np.full(NB,B);c[CUT[1:]-1]-=1
    f=np.stack([interactions(a) for a in r]).reshape(12,2,2,9,2,2).mean(2)
    ledger=np.stack([a['ledger'].reshape(-1,2,128,3,4).mean((0,2)) for a in r]).reshape(12,2,2,2,3,4).mean(2)
    z={}
    for d in [4,8]:
        i=d//4-1
        for label in ('Together','Staggered','Start','Switch','Return','Short','Ring','Text','Ink'):
            key=str(d)+'-'+label
            j=6 if label=='Short' else 0
            scores=[];hits=[]
            for o in (0,1):
                ix=visits(o,label)
                def sample(a):
                    return np.mean([a[:,i,o,:,CUT[v]:CUT[v+1]] for v in ix],0)
                m=sample(l)
                scores.append(m.mean(-1) if label in ('Ring','Text','Ink') else m[:,:,:,j])
                hits.append(sample(e)[:,:,:,int(j==6)])
            a=np.mean(scores,0)
            counts=c[CUT[ix[0]]:CUT[ix[0]+1]]
            g=z[key]={}
            g['curve']=(a.mean(0).reshape(9,-1,32).sum(2)/counts.reshape(-1,32).sum(1)).tolist()
            for name,sel in [('first',slice(1)),('early',slice(1,8)),('practice',slice(160,192)),('late',slice(-32,None)),('all',slice(None))]:
                if name=='practice' and a.shape[-1]<192:continue
                losses=a[:,:,sel].sum(2)/counts[sel].sum()
                h=field(losses)
                if label not in ('Ring','Text','Ink'):
                    h['error']=(np.mean(hits,0)[:,:,sel].sum(2)/counts[sel].sum()).mean(0).tolist()
                g[name]=h
                if label=='Together' and name in ('late','practice'):
                    t=int(name=='late')
                    strength=f[:,i,:,t,0];use=f[:,i,:,t,1]
                    h.update(strength=list(map(stat,strength.T)),benefit=list(map(stat,use.T)),
                        over=[stat(use[:,0]-v) for v in use.T],ideal=stat(.68-losses[:,0]),
                        ledger=ledger[:,i,t].mean(0).tolist())
    def gain(d,w):return np.array(z[f'{d}-Together'][w]['diff'][6]['values'])
    z['longer']=[dict(benefit=stat(f[:,i,0,1,1]-f[:,i,0,0,1]),saving=stat(gain(d,'late')-gain(d,'practice'))) for i,d in enumerate([4,8])]
    z['farther']=dict(benefit=stat(f[:,1,0,1,1]-f[:,0,0,1,1]),saving=stat(gain(8,'late')-gain(4,'late')))
    (BASE/'summary.json').write_text(json.dumps(z,indent=1,allow_nan=False)+'\n')
    return z
def fmt(a):return '%.5f [%.5f, %.5f] %d'%(a['mean'],a['lo'],a['hi'],a['wins'])
if __name__=='__main__':
    z=make()
    for d in (4,8):
        for w in ('practice','late'):
            h=z[f'{d}-Together'][w]
            print(d,w,'\n',np.round(h['mse'],5),np.round(h['error'],4))
            print('strength, use, fixed, cut, ideal',*[fmt(a) for a in [h['strength'][0],h['benefit'][0],h['over'][5],h['over'][4],h['ideal']]])
            print('use',np.round([v['mean'] for v in h['benefit']],6))
            print('diff',*[fmt(a) for a in h['diff'][1:]])
            print(np.round(h['ledger'],5))
        for name in ['Short','Staggered','Return','Text','Ink','Ring']:
            for w in (['first','early'] if name=='Return' else ['all' if name in ['Text','Ink','Ring'] else 'late']):
                h=z[f'{d}-{name}'][w];print(name,w,np.round(h['mse'],4),*[fmt(h['diff'][m]) for m in [5,6,8]])
    for item in z['longer']+[z['farther']]:print(*map(fmt,item.values()))
