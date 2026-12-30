from run import *
import json
POOL=NAMES+['Uniform','Best','Isolated']
draws=np.random.default_rng(889).integers(12,size=(20000,12))
def stat(x):
    return [x.mean(),*np.percentile(x[draws].mean(1),[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),int(x.argmin())]
def win(l):
    return dict(Both=np.r_[0:l-1,l:2*l-1],First=np.arange(l-1),Return=np.arange(l,2*l-1),Early=np.arange(l,l+128),End=np.arange(2*l-513,2*l-1))
def evidence(r,y,s,k):
    f=r['forecast'][k].astype(float)
    prior=f[:,7];last=np.vstack([np.zeros(8),f[:-1,0]])
    alt=(prior[:,None,:]+(y[k]-last)[:,:,None]*r['gain'][k]).clip(-1,1)
    t=np.arange(len(f))
    np.testing.assert_allclose(alt[t,r['choice'][k,:,0]],f[:,0],atol=1e-6)
    return f,alt[t[:,None],s[k,:,2:8]]
def case(i):
    l,d,_=job(i);y,s=stream(l,d,False)
    r=read(i)
    iso=[read(i-d+2+j)['forecast'][:,:,0] for j in range(2)]
    result={}
    for j in range(2):
        b=int(j!=d)*l;ii=np.r_[b:b+l,b+2*l:b+3*l];tt=np.arange(len(ii))
        rec={w:{m:[] for m in ['Hidden','Full','Unseen','Switch','Frequency']} for w in win(l)}
        for k in range(12):
            f,alt=evidence(r,y,s,k)
            u=ii;v=np.roll(ii,-1)
            a,best=s[k,v,0],s[k,v,1]
            target=y[k,v,None,:]
            losses=(f[u]-target)**2
            options=(alt[u]-target)**2
            bestidx=options.mean(-1).argmin(1)
            own=(iso[j][k].astype(float)-target[:,0])**2
            errs=np.concatenate([losses,options.mean(1)[:,None],options[tt,bestidx][:,None],own[:,None]],axis=1)
            choices=r['choice'][k,v]
            paths=choices[:,[0,1,2,3,4,1,0,0]]
            unseen=(losses.sum(2)-losses[tt,:,a]-np.take_along_axis(losses,paths[:,:,None],2)[:,:,0])/6
            jj=r['choice'][k,u]
            change=(jj!=r['choice'][k,np.maximum(0,u-1)]).astype(float)
            metrics=dict(Full=errs.mean(2),Hidden=errs[tt,:,best],Unseen=unseen,Switch=change,Frequency=np.eye(8)[jj])
            for w,mask in win(l).items():
                for key,value in metrics.items():rec[w][key].append(value[mask].mean(0).tolist())
        result[['Text','Ink'][j]+str(l)]=rec
    return result
def summarize(raw):
    out={}
    for name,pair in raw.items():
        data={}
        for w in pair[0]:
            data[w]={}
            for m in pair[0][w]:
                a=np.array([b[w][m] for b in pair])
                p=a.mean(0)
                z=dict(means=p.mean(0).tolist(),by_order=a.mean(1).tolist())
                if m in ['Full','Hidden','Unseen']:
                    z.update({key:stat(p[:,i]-p[:,0]) for i,key in enumerate(POOL[1:p.shape[1]],1)})
                    if m!='Unseen':
                        z['Cost']=stat(100*(p[:,0]/p[:,-1]-1))
                data[w][m]=z
        out[name]=data
    return out
if __name__=='__main__':
    raw={}
    for i in (0,1,4,5):
        for key,v in case(i).items():raw.setdefault(key,[]).append(v)
    (BASE/'raw.json').write_text(json.dumps(raw,allow_nan=False))
    z=summarize(raw)
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
    for name,d in z.items():
        print(name,'means',np.round(d['Both']['Hidden']['means'],5))
        for key in POOL[1:]:
            print(key,*np.round(d['Both']['Hidden'][key][:3],6))
        print('Full savings vs Uniform',*np.round(d['Both']['Full']['Uniform'][:3],6))
        for w in ['Return','Early','End']:print(w,*np.round(d[w]['Hidden']['Cost'][:3],2))
