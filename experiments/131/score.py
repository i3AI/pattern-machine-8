from run import *
import json
draws=np.random.default_rng(934).integers(12,size=(20000,12))
def windows(i):
    t=cut(i)//512
    for j,(name,v) in enumerate(zip(VISITS,ORDER)):
        a,b=t[j:j+2]
        parts={'All':range(5)}
        if v<0:parts.update(Early=[1],Late=[3],Inputs=[0,2])
        elif v==7:parts.update(Response=[1])
        elif v%2:
            parts.update(Target=[2,3,4])
            if v==3:parts.update(Far=[4])
        else:parts.update(Bits=[0,1],Ink=[2])
        for region,groups in parts.items():
            yield name+' whole '+region,np.arange(a,b),list(groups)
            if v<0:yield name+' first '+region,np.arange(a,a+32),list(groups)
            if v<0 or v%2:yield name+' end '+region,np.arange(b-(128 if v<0 else 16),b),list(groups)
    for name,k in [('Late',3),('Early',1)]:
        yield 'Pooled '+name,np.r_[t[7]-128:t[7],t[8]-128:t[8]],[k]
    for name,g in [('Ink',[2]),('Bits',[0,1]),('Prose',[0]),('Code',[1])]:
        yield 'Returning '+name,np.r_[t[3]:t[4],t[8]:t[9],t[10]:t[11]],g
    yield 'Lifetime',np.arange(t[-1]),list(range(5))
def detail(i):
    rows={};a=load(i)
    for name,idx,g in windows(i):
        u=a['score'][idx][:,:,g].sum((0,2))
        v=u[:,:3]/u[:,3,None]*[1,2,1]
        rows[name]=np.hstack((v,v-v[0]))
    return rows
def parts(i):
    a=load(i);t=cut(i)//512
    out=[]
    for j in (6,7):
        g=a['groups'][j-6]
        for start in [t[j],t[j]+128]:
            frame=np.arange(start,start+128)//32
            members=g[a['orders'][frame]]
            rate=(members[:,:,::2]==members[:,:,1::2]).mean((0,2))
            releases=np.arange((start+31)//32,(start+128+31)//32)
            moved=(a['cost'][releases-1].argmax(-1)>0).mean()
            out.append(np.r_[rate,moved])
    return np.array(out)
def main():
    assignment={}
    for j,n in enumerate(WIDTHS):
        a=np.stack([parts(i) for i in range(j,36,3)])
        a=np.concatenate((a,a[:,:,:1]-a[:,:,[1,3]]),axis=2)
        assignment[n]=dict(values=a.tolist(),mean=a.mean(0).tolist(),bounds=np.percentile(a[draws].mean(1),[2.5,97.5],axis=0).tolist())
    (BASE/'locations.json').write_text(json.dumps(assignment)+'\n')
    z={};keys=['prior','hidden','update','saving','unseen','change']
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
        for name in ['Pooled Late','Pooled Early']:
            print(n,name,*[round(v['mean'],6) for v in obj[name]['prior']],flush=True)
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
