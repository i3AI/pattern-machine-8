from score import *
def origins(r):
    # End (exclusive) of candidate fitting window, or zero for the practice map.
    source=np.zeros(K,int);record=[]
    for i,dest in enumerate(r['admitted'][:,0]):
        record.extend(source[r['selected'][32*i:32*i+32,0]])
        if dest>=0:source[dest]=32*i
    return np.array(record)
def explain(p,c):
    values={};curves=[];matches=[]
    for s in SEEDS:
        r=load(s,p,c)
        limits=r['limits'];masks,segment=windows(limits)
        new=np.isin(segment,[1,2,4]);start=limits[segment];t=np.arange(N)
        difference=r['loss'][:,0,0]-r['loss'][:,7,0]
        src=origins(r)
        match=(src>0)&(ORDER[segment[src-1]]==ORDER[segment])&(src<=start)&(segment[np.maximum(0,src-128)]==segment[src-1])
        out=dict(Early=difference[new&(t-start<128)].sum()/N,Rest=difference[new&(t-start>=128)].sum()/N,
                 Familiar=difference[~new].sum()/N,Total=difference.mean(),Match=match[masks['OtherEarly']].mean(),
                 Original=(src[masks['AEarly']]==0).mean())
        for name,v in out.items():values.setdefault(name,[]).append(v)
        matches.append([match[j:j+32].mean() for j in limits[[5,6,7,9,10]]])
        curves.append([r['loss'][limits[ix,None]+np.arange(128),:,:2].reshape(len(ix),16,8,M,2).mean((0,2))
                       for ix in ([1,2,4],[5,6,7,9,10])])
    q={k:dict(raw=v,stats=stat(np.array(v))) for k,v in values.items()}
    q['curve']=np.mean(curves,axis=0).tolist();q['matches']=matches
    return q
if __name__=='__main__':
    data={}
    for p,c in JOBS:
        q=data[c+str(p)]=explain(p,c)
        print(c,p,[(k,np.round(u['stats'][:3],4).tolist()) for k,u in list(q.items())[:6]])
        print('new',np.round(np.array(q['curve'])[0,:,0,0],3),'back',np.round(np.array(q['curve'])[1,:,0,0],3))
    (BASE/'extra.json').write_text(json.dumps(data,allow_nan=False))
