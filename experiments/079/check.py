from diagnose import *
def eq(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
ix=np.random.default_rng(879).integers(12,size=(20000,12))
C=np.stack([(ix==i).sum(1) for i in range(12)],1)
def verify(a,s):
    eq(s,[a.mean(),*np.quantile(C@a/12,[.025,.975]),(a>0).sum(),np.quantile(a,.5),a.min(),87900+a.argmin()])
def check(key,k,d,z,x):
    for i,s in enumerate(SEEDS):
        r=read(s,k,d)
        first=np.zeros(6144,bool);first[np.unique(r['obj'],return_index=True)[1]]=True
        t=np.arange(6144);mid=t//2048==1
        groups=dict(SourceLife=t>=0,SourceChange=mid,SourceReturn=t>=4096,SourceFirst=first&mid,
                    SourceUpdated=mid&(r['visit']>=3))
        h=np.arange(4096)//128
        windows=[h>=0,h<4,h<12,(h>=12)&(h<20),h==12,(h>=16)&(h<20),h>=20,h==20,h>=28]
        groups.update(dict(zip(spans,windows,strict=True)))
        for a in ('Early','LinkedStart','Back'):groups[a+'First']=groups[a]&first[2048:]
        assert set(groups)==set(z)
        for a,m in groups.items():
            u=z[a]['raw']
            assert u['count'][i]==m.sum()>0
            if a.startswith('Source'):
                n=10 if a=='SourceLife' else 12
                eq(u['work'][i],r['work'][m].mean());eq(u['energy'][i],r['energy'][m].mean())
                eq(u['regret'][i],(r['pay'][0,m].max(1)[:,None]-r['src_reward'][0,m,:n]).mean(0))
            else:
                n=9 if a in ('Broken','Entry','LateBroken','Back','Immediate','LateBack','BackFirst') else 8
                eq(u['observed'][i],sum(r['feedback'][m]))
                for v in range(2):
                    y=r['outcomes'][v,m];obs=y[np.arange(len(y))[:,None],r['choice'][v,m,:n]]
                    eq(u['reward'][i][v],obs.mean(0))
                    eq(u['regret'][i][v],(y.max(1)[:,None]-obs).mean(0))
                    eq(u['mse'][i][v],((obs-r['prediction'][v,m,:n])**2).mean(0))
        for a,b in [('LinkedStart',0),('Back',2560)]:
            tr=np.arange(b,b+1024);te=np.arange(b+1024,b+1536)
            lo=np.r_[0,r['ends'][:-1]]
            te=te[(r['visit'][te+2048]==1)&(lo[r['cur'][te+2048]]>=12*(b+3072))]
            g=r['group'][0]
            assert not np.intersect1d(r['obj'][2048+te],r['obj'][:b+3072]).size
            values=[len(te)]
            for vals in [*r['message'],r['query'],np.empty((N,0)),np.eye(3*k//4)[g]]:
                xx=np.column_stack((np.ones(N),vals));n=xx.shape[1]
                w=np.linalg.lstsq(np.vstack((xx[tr],np.eye(n))),np.vstack((r['table'][g[tr]],np.zeros((n,4)))),rcond=None)[0]
                pred=(r['options'][te]@(xx[te]@w)[...,None])[...,0]
                y=r['outcomes'][0,te]
                values.append((y.max(1)-y[np.arange(len(te)),pred.argmax(1)]).mean())
            eq(values,x[a]['raw'][i])
    for a,u in z.items():
        for m,y in u['raw'].items():eq(np.mean(y,axis=0),u['means'][m])
        v=np.array(u['raw']['regret'])
        source=a.startswith('Source')
        names=prior.NAMES if source else NAMES
        for label,y in (dict(Primary=v) if source else dict(Linked=v[:,0],Unrelated=v[:,1],Difference=v[:,0]-v[:,1])).items():
            for pair,st in u[label].items():
                i,j=next((i,j) for i,p in enumerate(names) for j,q in enumerate(names) if p+q==pair)
                verify(y[:,j]-y[:,i],st)
    for a,u in x.items():
        rows=np.asarray(u['raw'])
        eq(rows.mean(0),u['means'])
        for j,m in enumerate(MODELS):verify(rows[:,5]-rows[:,j+1],u['againstRaw'][m])
    print(key,'verified',flush=True)
if __name__=='__main__':
    z=json.loads((BASE/'summary.json').read_text());x=json.loads((BASE/'diagnosis.json').read_text())
    for key,(k,d) in cases.items():check(key,k,d,z[key],x[key])
