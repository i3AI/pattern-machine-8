"""Replay decisions from priority lists and regressions from explicit design matrices."""
from run import *
import json


def fit(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])[...,0]


def stat(x,y):
    samples=np.concatenate((x,y[...,None]),-1)
    return samples.swapaxes(-1,-2)@samples


def replay(items,raw,extra,age):
    m=len(items)*F*6
    ii=np.arange(m)
    row=ii[:,None]
    who=ii//(6*F)
    u=ii%F
    k=ii//F%6
    pool=np.array(SLOTS)[k]
    focal=np.array([a['focal'] for a in items])[who,u]
    addr=np.array([a['sites'] for a in items])[who,u]
    priority=np.array([a['priority'] for a in items])[who,u]
    assert np.all(focal[:,None]!=addr)
    def field(key):
        return np.stack([a[f'{age}_{j}_{key}'] for a in items for j in range(6)]).reshape(m,age+64,-1)
    links,lower,upper,loss,visits,coverage,share=map(field,['links','lower','upper','loss','visits','coverage','focalShare'])
    scores=np.zeros((m,132))
    times=np.full((m,132),-1)
    freq=np.zeros_like(times)
    g=np.zeros((m,132,10,10))
    own=np.zeros((m,6,6))
    reader=np.zeros((m,4,4))
    peak=0.
    for b in range(age+64):
        t=E-age+b
        pos=np.arange(12)
        if 400<=t<432:pos[[6,0]]=[0,6]
        near=np.isin((pos[addr]-pos[focal,None])%12,[1,11])
        valid=priority<pool[:,None]
        candidate=valid&((k[:,None]!=5)|near[row,priority%11])
        merit=np.where(candidate,scores[row,priority],-np.inf)
        last=np.where(valid,times[row,priority],9999)
        for j in range(2):
            top=merit.argmax(1)
            assert np.array_equal(priority[ii,top],links[:,b,j])
            merit[ii,top]=-np.inf
            last[ii,top]=9999
        third=np.where(k==5,((priority<11)&~near[row,priority%11]).argmax(1),last.argmin(1))
        assert np.array_equal(links[:,b,2],priority[ii,third])
        c=links[:,b].astype(int)
        assert np.all(np.diff(np.sort(c),axis=1)>0)
        assert np.array_equal(visits[:,b],freq[row,c])
        freq[row,c]+=1
        times[row,c]=t
        site=addr[row,c%11]
        view=(k==3)|(k==4)
        member=(c<11)|view[:,None]
        np.testing.assert_allclose(member.mean(1),share[:,b,0])
        physical=np.where(member,pos[site],-1)
        truth=np.column_stack([(pos[focal]-1)%12,(pos[focal]+1)%12])
        hit=(physical[:,:,None]==truth[:,None,:]).any(1).mean(1)
        assert np.array_equal(hit,coverage[:,b,0])
        private=raw[who,t,:,0,focal].astype(float)
        peers=np.empty((m,3,B))
        for j in range(3):
            ring=c[:,j]//11
            peers[:,j]=np.where((view&(ring>0))[:,None],extra[who,t,:,ring-1,site[:,j]],raw[who,t,:,ring,site[:,j]])
        x=np.stack([np.ones((m,H))]+[private[:,i:i+H] for i in range(4)],-1)
        x9=np.concatenate((np.broadcast_to(x[:,None],(m,3,H,5)),np.stack([peers[:,:,i:i+H] for i in range(4)],-1)),-1)
        a=g[row,c]
        v=fit(a)
        idx=[0,1,2,3,4,9]
        v[...,:5]-=fit(a[:,:,idx][:,:,:,idx])
        p=fit(own)
        w=fit(reader)
        if t==E:old=w.copy()
        err=max(np.abs(w-upper[:,b]).max(),np.abs(np.column_stack([p,v.reshape(m,-1)])-lower[:,b]).max())
        peak=max(peak,err)
        assert peak<1e-8,peak
        base=np.einsum('mtf,mf->mt',x,p)
        d=np.einsum('mktf,mkf->mtk',x9,v)
        def read(q):return base+np.einsum('mtk,mk->mt',d,q)
        allpred=np.stack([read(w),base+d[:,:,0],base+d.sum(2),read(old if t>=E else w),base],axis=1)
        if t in (E,A,R):
            # Substitute future values in every selected stream after first issue.
            ownprobe=private.copy()
            otherprobe=peers.copy()
            ownprobe[:,4:]+=1
            otherprobe[:,:,4:]-=3
            px=np.column_stack([np.ones(m),ownprobe[:,:4]])
            correction=np.stack([(np.column_stack([px,otherprobe[:,j,:4]])*v[:,j]).sum(1) for j in range(3)],1)
            np.testing.assert_allclose((p*px).sum(1)+(w*correction).sum(1),allpred[:,0,0],atol=1e-10)
        y=private[:,7:]
        np.testing.assert_allclose(((allpred-y[:,None])**2).sum(2),loss[:,b],rtol=1e-10,atol=1e-9)
        res=y-base
        benefit=(res**2).mean(1)[:,None]-((res[:,:,None]-d)**2).mean(1)
        scores*=.95
        scores[row,c]=.5*(scores[row,c]+benefit)
        g[row,c]=.8*a+stat(x9,np.repeat(y[:,None],3,axis=1))
        own=.8*own+stat(x,y)
        reader=.8*reader+stat(d,res)
    return peak


def scores(items,r):
    vals=[]
    for age in AGES:
        for j in range(6):
            for label,(l,h) in {'stable':(0,16),'whole':(0,64),'late':(32,48),'final':(48,64)}.items():
                errs=np.array([a[f'{age}_{j}_loss'][:,age+l:age+h].reshape(-1,5).sum(0) for a in items])
                v=1-errs/errs[:,4,None]
                ref=np.array(r['phase'][label][str(age)]['values'])[:,j]
                np.testing.assert_allclose(v,ref,atol=1e-10)
                if label=='stable' and j in (0,2):vals.append(v[:,0])
    effect=(vals[3]-vals[1])-(vals[2]-vals[0])
    rng=np.random.default_rng(842)
    bounds=np.percentile(rng.choice(effect,(20000,20)).mean(1),[2.5,97.5])
    np.testing.assert_allclose([effect.mean(),*bounds],r['diffs']['stable']['2']['interaction'][:3])


if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==40
    summary=json.loads((BASE/'summary.json').read_text())
    for case in CASES:
        files=[load(s,case) for s in SEEDS]
        for j in range(0,20,5):
            raw,extra=generate(SEEDS[j:j+5],case)
            items=files[j:j+5]
            for i,a in enumerate(items):
                assert digest(raw[i])==a['rawHash'] and digest(extra[i])==a['extraHash']
                np.testing.assert_array_equal(raw[i,:,:,0],a['raw'])
                for k,v in config(SEEDS[j+i]).items():np.testing.assert_array_equal(v,a[k])
                assert a['focal'].size==len(set(a['focal']))==4
                if case=='Traffic':
                    assert np.all(np.sum(2*raw[i]+2,axis=-1)==19)
                for age in AGES:
                    for kind in range(1,6):
                        np.testing.assert_array_equal(a[f'{age}_{kind}_loss'][:,:,4],a[f'{age}_0_loss'][:,:,4])
            print(case,j,[replay(items,raw,extra,age) for age in AGES],flush=True)
        scores(files,summary[case])
        print(case,'interaction, search, timings, fits and all squared errors verified',flush=True)
