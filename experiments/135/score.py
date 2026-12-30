from run import *
import json
draws=np.random.default_rng(938).integers(12,size=(20000,12))
def windows(i):
    t=cut(i)//1024
    for j,name in enumerate(VISITS):
        a,b=t[j:j+2]
        parts={'All':list(range(8))}
        if j>=11:parts.update(Early=[1,5],Late=[3,7],Changed=[7],Stable=[3],Inputs=[0,2,4,6])
        elif j in [1,4,7]:parts.update(Early=[1],Late=[3],Inputs=[0,2])
        elif j==10:parts.update(Response=[1])
        elif j in [2,5,8]:
            parts.update(Target=[2,3,4])
            if j==5:parts.update(Far=[4])
        else:parts.update(Bits=[0,1],Ink=[2])
        for region,groups in parts.items():
            yield name+' whole '+region,np.arange(a,b),groups
            if j>=11 and region not in ('Changed','Stable'):yield name+' first '+region,np.arange(a,a+128),groups
            if j not in [0,3,6,9]:
                L=512 if j>=11 else 64 if j in [1,4,7] else 8
                yield name+' end '+region,np.arange(b-L,b),groups
    for name,k in [('Late',[3,7]),('Early',[1,5]),('Changed',[7]),('Stable',[3])]:
        yield 'Pooled '+name,np.r_[t[12]-512:t[12],t[13]-512:t[13]],k
    for name,g in [('Ink',[2]),('Bits',[0,1]),('Prose',[0]),('Code',[1])]:
        yield 'Returning '+name,np.r_[t[3]:t[4],t[6]:t[7],t[9]:t[10]],g
    yield 'Lifetime',np.arange(t[-1]),list(range(8))
def detail(i):
    rows={};a=load(i)
    for name,idx,g in windows(i):
        u=a['score'][idx][:,:,g].sum((0,2))
        assert np.all(u[:,4]>0), (name,i)
        v=u[:,[0,1,2,3,5,6]]/u[:,4,None]*[1,2,1,1,1,1]
        rows[name]=np.hstack((v,v-v[0]))
    return rows
def main():
    z={};keys=['prior','hidden','middle','upper','local','limit','saving','unseen','zmse','qmse','lmse','limitdiff']
    for j,n in enumerate([16,32,128,'growth']):
        if j<3:
            rows=[detail(i) for i in range(j,36,3)]
            matrix=np.array([list(r.values()) for r in rows])
            if j==0:small=matrix.copy()
        else:matrix=matrix-small
        # Linear bootstrap followed by quantiles over paired groups.
        weights=np.stack([(draws==i).sum(1) for i in range(12)],1)/12
        flat=matrix.reshape(12,-1)
        limits=np.empty((2,flat.shape[1]))
        for a in range(0,flat.shape[1],128):
            limits[:,a:a+128]=np.percentile(weights@flat[:,a:a+128],[2.5,97.5],axis=0)
        limits=limits.reshape((2,)+matrix.shape[1:])
        obj={}
        for w,name in enumerate(rows[0]):
            obj[name]={}
            for k,key in enumerate(keys):
                vals=[]
                for m,v in enumerate(matrix[:,w,:,k].T):
                    lo,hi=limits[:,w,m,k]
                    vals.append(dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),worst=v.min(),median=np.median(v),seed=int(v.argmin()),values=v.tolist()))
                obj[name][key]=vals
        z[n]=obj
        for name in ['Pooled Late','Link end Late','Invert end Late']:
            print(n,name,*[round(v['mean'],6) for v in obj[name]['prior']],flush=True)
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
