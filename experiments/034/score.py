import json
import numpy as np
from run import BASE,N,F,R,DST,METHODS,SEEDS,CASES,load

WINDOWS={'Common':(3072,4096),'Split start':(4096,4224),'Split':(7168,F),
         'Next':(F+1,F+2),'Early':(F+1,F+129),'Changed':(R-1024,R),
         'Reunion':(R,R+128),'Return':(N-1024,N),'Lifetime':(0,N)}
GROUPS=['Active','A→C','C→A','A1','A2–A4','Weaker']


def losses(a):
    y=a['y'].reshape(N,3,4)
    target=np.stack([y[np.arange(N),DST[a['schedule']]],y[:,2],y[:,0]],axis=1)
    e=(a['pred'].astype(float)-target[:,:,None])**2
    return np.concatenate([e.mean(-1),e[:,2:3,:,0],e[:,2:3,:,1:].mean(-1)],axis=1)


def measure(a):
    loss=losses(a)
    diff=a['z'][:,0]!=a['z'][:,1]
    def subset(ix):
        mse=loss[ix].mean(0)
        saved=1-mse/mse[:,5,None]
        return dict(n=len(ix),mse=mse.tolist(),saved=np.vstack([saved,saved[1:3].min(0)]).tolist())
    result={k:subset(np.arange(i,j)) for k,(i,j) in WINDOWS.items()}
    result['Disagree']=subset(np.where(diff[R-1024:R])[0]+R-1024)
    windows=[]
    for t in range(F,R,128):
        ids=np.flatnonzero(diff[t:t+128])+t
        assert len(ids)>0
        windows.append(subset(ids)['saved'][3])
    result['bins']=windows
    result['recovery']=next((i*128 for i in range(15) if min(windows[i][0],windows[i+1][0])>=.4),None)
    return result


def interval(v):
    ix=np.random.default_rng(834).integers(20,size=(20000,20))
    return np.array([v.mean(0),*np.percentile(v[ix].mean(1),[2.5,97.5],axis=0)]).T.tolist()


def aggregate(rows):
    out=dict(rows=rows)
    for k in [*WINDOWS,'Disagree']:
        saved=np.array([r[k]['saved'] for r in rows])
        out[k]=dict(n=sum(r[k]['n'] for r in rows),saved=saved.mean(0).tolist(),
                    mse=np.mean([r[k]['mse'] for r in rows],axis=0).tolist(),
                    weak=interval(saved[:,5]),a1=interval(saved[:,3]))
    out['bins']=np.array([r['bins'] for r in rows]).mean(0).tolist()
    def get(k,g=5,m=0):return np.array([r[k]['saved'][g][m] for r in rows])
    out['contrast']=c={}
    for label,k,g,ids in [('Changed','Changed',5,[6,3,7]),('A1','Disagree',3,[8,2,6])]:
        for j in ids:c[label+' vs '+METHODS[j]]=interval(get(k,g)-get(k,g,j))
    c['Old change']=interval(get('Return',2,1)-get('Common',2))
    out['failed']=[s for s,v in zip(SEEDS,get('Disagree',3)) if v<=0]
    gates={k:get(k).mean()>=v for k,v in [('Common',.85),('Return',.85),('Split',.5),('Changed',.5)]}
    gates.update({k:v[1]>0 for k,v in c.items() if k!='Old change'})
    gates.update(A1=get('Disagree',3).mean()>=.4,wins=len(out['failed'])<=4,
        unaffected=get('Early',4).mean()>=.4,old=get('Return',2,1).mean()>=.75,
        preservation=c['Old change'][0]>=-.10,opportunity=get('Disagree',3,4).mean()>=.40)
    out['gates']={k:bool(v) for k,v in gates.items()}
    return out


if __name__=='__main__':
    results={}
    for case in CASES:
        results[case]=r=aggregate([measure(load(s,case)) for s in SEEDS])
        print(case,r['gates'],r['failed'])
        print(METHODS)
        for k in [*WINDOWS,'Disagree']:
            print(k,r[k]['n'],np.round(100*np.array(r[k]['saved'])[5 if k!='Disagree' else 3],1),
                  'Two A1 A234',np.round(100*np.array(r[k]['saved'])[3:5,0],1))
        print('contrasts',r['contrast'])
        print('recovery',[a['recovery'] for a in r['rows']])
        print('a1 bins',np.round(np.array(r['bins'])[:,0]*100,1))
    (BASE/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
