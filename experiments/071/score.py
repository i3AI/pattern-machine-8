from run import *
import json
weights=np.eye(16)[np.random.default_rng(871).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def summary(x):
    return dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(NAMES)},
                diff={m+'-'+a:stat(x[:,i]-x[:,j]) for i,m in enumerate(NAMES) for j,a in enumerate(NAMES)
                      if j in (0,6) and i!=j})
def windows(lim):
    j=np.arange(N)
    k=np.searchsorted(lim,j,side='right')-1
    early=j<lim[k]+32
    late=j>=lim[k+1]-128
    new=np.isin(k,[1,2,4])
    ret=(k>0)&~new
    original=ORDER[k]==0
    out={'Lifetime':j>=0,'Original':k==0,'Final':k==11,'Quiet':(j>=64)&(j<128)}
    for name,flag in [('New',new),('Back',ret),('A',ret&original),('Other',ret&~original)]:
        out[name+'Early']=flag&early
        out[name+'Late']=flag&late
    return out,k
def score(p,c):
    records=[load(s,p,c) for s in SEEDS]
    values={};counts=[];curve=[];usage=[]
    for r in records:
        masks,k=windows(r['limits'])
        assert np.isfinite(r['loss']).all() and np.isfinite(r['fork']).all()
        for title,mask in masks.items():
            x=r['loss'][mask].mean(0)
            for i,suffix in enumerate(('Cost','Error','Energy')):
                values.setdefault(title+suffix,[]).append(x[:,i])
            values.setdefault(title+'Fork',[]).append(r['fork'][mask].mean()-x[0,0])
        admissions=r['admitted']>=0
        counts.append(np.stack([admissions[k[31::32]==j].sum(0) for j in range(12)]))
        times=r['limits'][[5,6,7,9,10],None]+np.arange(128)
        curve.append(r['loss'][times,:,0].reshape(5,16,8,M).mean((0,2)))
        events=np.cumsum(admissions[:,0])
        # Creation block of each active memory. Block zero denotes the practice map.
        origin=np.zeros(K,int);per=[]
        for j,dest in enumerate(r['admitted'][:,0]):
            per.extend(origin[r['selected'][j*32:j*32+32,0]]*32)
            if dest>=0:origin[dest]=j+1
        per=np.array(per)
        back=masks['OtherEarly']
        usage.append([(per[back]<r['limits'][k[back]]-128).mean(),(per[back]==0).mean(),int(events[-1])])
    out={}
    for name,rows_ in values.items():
        x=np.stack(rows_)
        out[name]=dict(raw=x.tolist(),stats=stat(x)) if name.endswith('Fork') else summary(x)
    x=np.array(out['ALateCost']['raw'])
    out.update(tolerance=stat(1.05*x[:,5]-x[:,0]),width=[int(np.linalg.matrix_rank(r['P'])) for r in records],
               admissions=np.stack(counts).tolist(),usage=usage,curve=np.mean(curve,axis=0).tolist())
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for p,c in JOBS:
        r=data[c+str(p)]=score(p,c)
        print(c,p,*NAMES)
        for k in ['Lifetime','Original','NewEarly','NewLate','AEarly','ALate','OtherEarly','OtherLate','Final']:
            print(k,*[round(x[0],4) for x in r[k+'Cost']['stats'].values()])
        for key,ms in [('NewLate',['Idle-Known','First-Known','First-Earn','Pool-Earn','Idle-Earn']),('ALate',['Idle-Earn']),('OtherLate',['Idle-Earn']),('OtherEarly',['Last-Earn','Recent-Earn']),('Lifetime',['Clock-Earn','Recent-Earn'])]:
            print(key,' '.join(m+' '+str(round(r[key+'Cost']['diff'][m][1],5)) for m in ms))
        print('tolerance',np.round(r['tolerance'][:4],5),'fork',np.round(r['OtherEarlyFork']['stats'][:4],5))
        print('width',np.mean(r['width']),'counts',np.mean(np.sum(r['admissions'],1),0),'usage',np.mean(r['usage'],0))
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
