from run import *
import json
WINDOWS=dict(Before=(G-512,G),Hidden=(G,H),Late=(H-512,H),Early=(H,H+128),Return=(H,D))
draw=np.eye(16)[np.random.default_rng(865).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(draw@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def summary(x):
    return dict(raw=x.tolist(),mean=dict(zip(NAMES,x.mean(0))),stats={m:stat(x[:,i]) for i,m in enumerate(NAMES)},
        diff={m+'-'+v:stat(x[:,i]-x[:,j]) for j,v in enumerate(NAMES[:5]) for i,m in enumerate(NAMES) if i!=j})
def paired(r):
    f=r['fork'];p=r['branches'];y=r['target'];cmd=r['act']
    e=p-y[:,:,None]
    goal=r['goal'][f,None,None]
    cost=((y[:,:,None]+.8*cmd-goal)**2).mean(3)
    err=(e**2).mean(3)
    dp=p[:,1]-p[:,0];dy=y[:,1]-y[:,0]
    savings=1-((dp-dy[:,None])**2).sum((0,2))/(dy**2).sum()
    ids=r['pick'][f,:5]
    hit=np.column_stack(((ids[:,:,None]==r['pair'][f,None]).any(2),np.zeros(len(f)),np.ones(len(f)),np.zeros((len(f),2))))
    return dict(Sensor=cost[:,0].mean(0),World=cost[:,1].mean(0),Paired=cost.mean((0,1)),SensorError=err[:,0].mean(0),
                WorldError=err[:,1].mean(0),PairError=err.mean((0,1)),Contrast=savings,Hit=hit.mean(0),Response=(dp**2).mean((0,2)),
                Mirror=((y[:,0,None]+.8*cmd[:,1]-goal[:,0])**2).mean((0,2)))
def score(d,c):
    rows=[load(s,d,c) for s in SEEDS]
    result={'count':[len(r['fork']) for r in rows],'actualSensor':[int(r['sensor'][r['fork']].sum()) for r in rows]}
    x=np.stack([r['loss'] for r in rows])
    assert np.isfinite(x).all()
    result['curve']=x.mean(0).reshape(-1,128,K,2).mean(1).transpose(2,1,0).tolist()
    for key,(l,h) in WINDOWS.items():
        for i,name in enumerate(['Error','Cost']):result[key+name]=summary(x[:,l:h,:,i].mean(1))
    forks=[paired(r) for r in rows]
    for key in forks[0]:result[key]=summary(np.stack([z[key] for z in forks]))
    return result
def decisions(q):
    for m in ['Predict','Change','Random','Sweep']:
        tests=[(key,b) for key,baselines in [('HiddenError',['Raw','Hold']),('HiddenCost',['Raw','Hold','Idle']),('Paired',['Hold']),('ReturnCost',['Idle'])] for b in baselines]
        misses=[key+' '+b for key,b in tests if q[key]['diff'][b+'-'+m][1]<=0]
        if q['Contrast']['stats'][m][1]<=0:misses.append('contrast')
        print(m,misses)
    for m,others in [('Predict',['Change','Wrong','Sweep','Random']),('Change',['Sweep','Random'])]:
        print(m,[(key,b) for key in ['HiddenCost','Paired'] for b in others if q[key]['diff'][b+'-'+m][1]<=0])
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    out={}
    for i in range(4):
        d,c=jobs(i);z=out[c+str(d)]=score(d,c)
        print(c,d,sum(z['count']),*NAMES)
        for m in ['HiddenError','HiddenCost','ReturnCost','Paired','Sensor','World','Contrast','Hit','Mirror']:
            print(m,*np.round(list(z[m]['mean'].values()),4))
        decisions(z)
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False))
