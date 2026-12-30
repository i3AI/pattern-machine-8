from run import *
import json
boot=np.random.default_rng(897).integers(12,size=(20000,12))
def stat(v):
    a=np.asarray(v)
    assert a.shape==(12,)
    l,h=np.quantile(a[boot].mean(1),[.025,.975])
    return dict(mean=a.mean(),lo=l,hi=h,wins=int(sum(a>0)),median=np.median(a),worst=a.min(),seed=int(a.argmin()),values=a.tolist())
def region(label,o):
    visits={'A+B':[4,6+1,8,10],'C':[5,11],'First':[0,1,2],'Returns':[4,5,7,8,10,11],
            'Controlled':[0,1,2,4,5,7,8,10,11],'Text':[3,12] if o==0 else [6,9],'Ink':[6,9] if o==0 else [3,12]}
    return visits[label]
def blocks(label,o,window):
    a=[]
    for j in region(label,o):
        b=np.arange(CUT[j],CUT[j+1])
        a.extend(dict(first=b[:1],early=b[1:8],late=b[-16:],all=b)[window])
    return np.array(a)
def make():
    assert len(list((BASE/'runs').glob('*.npz')))==24
    r=[load(i) for i in range(24)]
    loss=np.stack([z['loss'] for z in r]).reshape(12,2,8,NB,16)
    res={}
    cnt=np.full(NB,B);cnt[CUT[1:]-1]-=1
    for lab,site in [('Returns',[0]),('A+B',[0]),('C',[0]),('First',[0]),('Short',[6]),('Other',[i for i in range(16) if i not in (0,6)]),('Ring',list(range(16))),('Controlled',list(range(16))),('Text',list(range(16))),('Ink',list(range(16)))]:
        z=res[lab]={}
        key='Returns' if lab in ('Short','Other','Ring') else lab
        for window in ('first','early','late','all'):
            l=[]
            for o in (0,1):
                idx=blocks(key,o,window)
                l.append(loss[:,o][:,:,idx][:,:,:,site].mean(-1).sum(-1)/cnt[idx].sum())
            m=np.mean(l,0)
            delta=100*(m-m[:,0,None])/m[:,7,None]
            gains=100*(1-m/m[:,7,None])
            z[window]=dict(mse=m.mean(0).tolist(),gains=[stat(a) for a in gains.T],diff=[stat(a) for a in delta.T])
        curves=[]
        for o in (0,1):
            curves.extend([loss[:,o,:,a:b][:,:,:,site].mean((0,3))/cnt[a:b] for j in region(key,o) for a,b in [CUT[j:j+2]]])
        n=min(a.shape[-1] for a in curves)
        z['curve']=np.mean([a[:,:n] for a in curves],0).tolist()
        z['length']=n
    a=np.stack([v['stats'][0] for v in r])
    allp=np.stack([v['pick'][0,:,:,0] for v in r])
    prev=np.maximum(allp,0).astype(int)
    age=np.arange(NB)[None,:,None]-prev
    tags=np.array(list(VIS))[np.searchsorted(CUT[1:],np.arange(NB),side='right')]
    m=allp>=0
    same=(tags[prev]==tags[None,:,None])
    visit=np.searchsorted(CUT[1:],np.arange(NB),side='right')
    before=visit[prev]<visit[None,:,None]
    later=np.column_stack([a[:,1:,1],np.zeros(24)])
    assert np.max(abs(later[a[:,:,6]==0]))<1e-9
    hist={}
    for name,b in [('All',np.ones(NB,bool)),('Return start',np.isin(np.arange(NB),blocks('Returns',0,'first'))),
           ('Return early',np.isin(np.arange(NB),blocks('Returns',0,'early'))),
           ('Return all',np.isin(np.arange(NB),blocks('Returns',0,'all'))),('Raw',np.isin(tags,['X','Y']))]:
        mask=b[None,:]&(a[:,:,6]>0)
        mask[:,-1]=False
        picks=m&mask[:,:,None]
        dual=mask&(a[:,:,6]>=2)
        def totals(q):return stat((q*mask).sum(1).reshape(12,2).mean(1))
        hist[name]=dict(blocks=int(mask.sum()),sites=int(picks.sum()),earlier=int((picks&before).sum()),
            same=int((picks&before&same).sum()),medianAge=float(np.median(age[picks])) if picks.any() else None,
            multi=int(dual.sum()),bad=int((mask&(a[:,:,5]<0)).sum()),badMulti=int((dual&(a[:,:,5]<0)).sum()),
            conflict=int((dual&(a[:,:,4]>0)&(a[:,:,5]<0)).sum()),futureBad=int((mask&(later<0)).sum()),
            mean=[totals(q) for q in (a[:,:,3],a[:,:,4],a[:,:,5],later)],whole=int(((a[:,:,2]>np.log(128))&b).sum()),
            missed=int(((a[:,:,2]>np.log(128))&b&(a[:,:,6]==0)).sum()))
    res['history']=hist
    res['changes']=np.stack([v['stats'][:,:,6].sum(1) for v in r]).sum(0).tolist()
    def ok(label,win,methods,floor=0):
        return all(res[label][win]['diff'][i]['lo']>floor for i in methods)
    res['criteria']=[ok('Returns','early',[3,4,5,7]),ok('A+B','early',[5]),ok('C','early',[5]),ok('Short','all',[5],-2),
                     ok('Returns','early',[1,2]),all(ok(l,'all',[5,7]) for l in ['Text','Ink'])]
    return res
if __name__=='__main__':
    z=make()
    (BASE/'summary.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    for lab in list(z)[:10]:
        print(lab)
        for k in (['first','early','late','all'] if lab=='Returns' else ['early','all']):
            m=z[lab][k];print(k,np.round([v['mean'] for v in m['gains']],3),'diff lows',np.round([v['lo'] for v in m['diff']],2))
    print(z['criteria'],z['changes'])
    for label,u in z['history'].items():
        print(label,{k:u[k] for k in u if k!='mean'},np.round([v['mean'] for v in u['mean']],2))
