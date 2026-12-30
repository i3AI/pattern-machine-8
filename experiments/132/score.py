from run import *
import json
draws=np.random.default_rng(936).integers(12,size=(20000,12))
def windows(i):
    t=cut(i)//512
    for j,(name,v) in enumerate(zip(VISITS,ORDER)):
        a,b=t[j:j+2]
        parts={'All':range(8)}
        if j>=12:parts.update(Early=[1,5],Late=[3,7],Short=[3],Long=[7],EarlyShort=[1],EarlyLong=[5],Inputs=[0,2,4,6])
        elif v<0:parts.update(Early=[1],Late=[3],Inputs=[0,2])
        elif v==7:parts.update(Response=[1])
        elif v%2:
            parts.update(Target=[2,3,4])
            if v==3:parts.update(Far=[4])
        else:parts.update(Bits=[0,1],Ink=[2])
        for region,groups in parts.items():
            yield name+' whole '+region,np.arange(a,b),list(groups)
            if v<0:yield name+' first '+region,np.arange(a,a+32),list(groups)
            if v<0 or v%2:yield name+' end '+region,np.arange(b-(128 if v<0 else 16),b),list(groups)
    for name,k in [('Late',[3,7]),('Early',[1,5]),('Short',[3]),('Long',[7])]:
        yield 'Pooled '+name,np.r_[t[13]-128:t[13],t[14]-128:t[14]],k
    for name,g in [('Ink',[2]),('Bits',[0,1]),('Prose',[0]),('Code',[1])]:
        yield 'Returning '+name,np.r_[t[3]:t[4],t[8]:t[9],t[10]:t[11]],g
    yield 'Lifetime',np.arange(t[-1]),list(range(8))
def detail(i):
    rows={};a=load(i)
    for name,idx,g in windows(i):
        u=a['score'][idx][:,:,g].sum((0,2))
        v=u[:,:3]/u[:,3,None]*[1,2,1]
        rows[name]=np.hstack((v,v-v[0]))
    return rows
def clock(i):
    a=load(i);t=cut(i);v=a['marks'];s=v.shape[1]
    counts=(v>0).sum(1);rel=np.r_[0,counts.cumsum()//s]
    r=[]
    for j in [12,13,-1]:
        if j>=0:
            h=t[j+1];l=h-65536
            slow=a['regions'][j,::4]>=4
        else:
            l,h=0,t[-1];slow=np.arange(s)%2==0
        total=counts[l:h].sum();step=rel[h]-rel[l]
        old=rel[h-512]-rel[max(0,l-512)]
        rates=(v[l:h]>0).mean(0)*1000
        sh,lo=(rates[~slow].mean(),rates[slow].mean()) if j>=0 else (0.,0.)
        timeout=(v[l:h]==2).sum()
        overwritten=a['lost'][l//512:h//512].sum(0)
        r.append([total,timeout,timeout/total,rates.mean(),sh,lo,lo-sh,step,old,(h-l)//32,step*32/(h-l),*overwritten])
    row=np.array(r)
    return np.vstack((row, row[:2].mean(0)))
def main():
    assignment={}
    for j,n in enumerate(WIDTHS):
        a=np.stack([clock(i) for i in range(j,36,3)])
        assignment[n]=dict(values=a.tolist(),mean=a.mean(0).tolist(),bounds=np.percentile(a[draws].mean(1),[2.5,97.5],axis=0).tolist())
    (BASE/'clocks.json').write_text(json.dumps(assignment)+'\n')
    z={};keys=['prior','hidden','energy','saving','unseen','difference']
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
        for name in ['Pooled Late','Pooled Short','Pooled Long']:
            print(n,name,*[round(v['mean'],6) for v in obj[name]['prior']],flush=True)
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
