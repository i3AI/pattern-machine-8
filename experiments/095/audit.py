"""Independent chronology, explicit interventions and truth-table enumeration."""
from diagnose import *
def same(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def flip(x,fore,maps,t,i):
    # Simulate two worlds for this incoming sign with all other evidence fixed.
    vals=[]; start=i
    for h in (-1,1):
        i=start
        loss=0.
        for r in range(t,64):
            index=int(x[r,i]>0)*2+int(h>0)
            loss+=(x[r+1,i]-fore[i,index])**2
            h=maps[i,index]
            i=(i+1)%x.shape[1]
        vals.append(loss)
    return vals[0]-vals[1]
def independent(inp,m,raw,blocks):
    x,tie,short,rule=inp
    loss,code,ex,s=raw
    n=x.shape[1]; site=np.arange(n)
    sums=np.zeros((n,4));counts=sums.copy();pref=sums.copy()
    last=np.ones(n,int)
    static=np.arange(4)
    for b in range(blocks):
        fore=sums/(1+counts)
        same(fore,s[b,:,:,0])
        same(pref,s[b,:,:,1],1e-9)
        maps=np.where(pref==0,tie,np.sign(pref))
        if m==2:maps=maps[:,[0,0,2,2]]
        if m>=6:maps[:]=1
        if m==8:maps=np.array([[-1,-1,1,1],[-1,1,-1,1],[1,-1,-1,1],[1,1,1,1]])[rule[b]]
        same(code[b],(maps>0)@(2**static))
        o=b*64
        low=(x[o:o+64]>0).astype(int)*2
        key=low.copy()
        arrival=np.empty_like(key)
        sent=np.empty_like(key)
        for t in range(64):
            arrival[t]=short[o+t] if m==7 else np.roll(last,1)
            key[t]+=(arrival[t]>0)
            last=sent[t]=maps[site,key[t]]
        y=x[o+1:o+65]
        guess=fore[site,key]
        same(ex[o:o+64],np.array([guess[:,0],arrival[:,0],sent[:,0]]).T)
        same(loss[b],((guess-y)**2).sum(0))
        feature=key[:,:,None]==static
        sums=.9*sums+(feature*y[:,:,None]).sum(0)
        counts=.9*counts+feature.sum(0)
        if m not in (3,6,7,8):
            ret=(fore[site,low]-y)**2-(fore[site,low+1]-y)**2
            gate=(maps[site,low+1]-maps[site,low])/2
            if m!=1:
                for t in reversed(range(63)):
                    ret[t]+=np.roll(ret[t+1],-1)*(1 if m==4 else gate[t])
            if m==0 and b in [1,31,127,128,256,382]:
                for t in (0,17,48,63):
                    for i in range(n):same(flip(x[o:],fore,maps,t,i),ret[t,i])
            teach=np.roll(ret,(-1 if m!=5 else -33,-1),axis=(0,1))[:-1]
            if m==2:feature=(low[:,:,None]==static)
            pref=.9*pref+(feature[:-1]*teach[:,:,None]).sum(0)
def truth(z,select,d,o):
    # All initial incoming signs and all d-tuples. Check intervention by flipping the first public bit.
    bits=((np.arange(2**(d+1))[:,None]>>np.arange(d+1))&1)*2-1
    pos=np.arange(4)[:,None]*(d+1)-d+np.arange(d)
    for b in (0,18,127,128,255,256,347,383):
        cols=z[b,pos]
        target=(bits[None,:,1:]*np.ones((4,1,d),int))
        pick=select.copy()
        if (b//128+o)%2==0:pick[:,1:]=0
        ref=np.where(pick[:,None,:],target,1).prod(2)
        h=np.broadcast_to(bits[:,0],ref.shape)
        for j in range(d):
            def fire(v):return ((cols[:,j,None]>>(2*(bits[:,j+1]>0)+(v>0)))&1)*2-1
            h=fire(h)
            twin=-h if j==0 else fire(twin)
        f=factors(z,select,d,o)[b]
        same(f[:,0],abs((ref*h).mean(1)))
        same(f[:,1],(h!=twin).mean(1))
def audit(k,d):
    a=load(k,d)
    data,tie,pol,noise,select,offset=config(k,d)
    for name,v in zip(('tie','signs','select','offset'),(tie,pol,select,offset)):same(a[name],v)
    n=4*(d+1)
    for o in range(3):
        inp=world(k,d,o)
        x,_,short,rule=inp
        ticks=np.arange(T)
        for site in range(n):
            if site%(d+1) or o==2:same(x[:,site],data[d:,site])
            else:
                r=site//(d+1)
                want=noise[:,r]*pol[r]*data[:T,site-d]
                for j in range(1,d):
                    if select[r,j]:
                        mask=((ticks//V)%2!=o)
                        want[mask]*=data[ticks[mask]+j,site-d+j]
                same(x[1:,site],want)
            same(short[d:,site],x[:T-d,site-d])
        t=a[f't{o}']
        same(a[f'obs{o}'],x[t]);same(a[f'y{o}'],x[t+1,0])
        assert len(t)==21 and np.isin(x,[-1,1]).all()
        e=[]
        for j,m in enumerate(range(9) if o<2 else [0,6]):
            raw=compute(inp,m,k==0 and o<2)
            loss,code,ex,s=raw
            same(loss.astype('f'),a[f'loss{o}'][j],0)
            same(code,a[f'code{o}'][j],0)
            same(ex[t].astype('f'),a[f'ex{o}'][j],0)
            e.append((ex[:,0]-x[1:,0])**2)
            if k==0 and o<2:independent(inp,m,raw,B if m==0 else 5)
            if m==0 and o<2:
                truth(code,select,d,o)
                if k==0:
                    alt=x.copy()
                    alt[97:]*=-1
                    same(compute((alt,*inp[1:]),m,blocks=2)[2][:97],ex[:97],0)
        diff=(e[0]-e[-1]).reshape(3,-1)
        same(t.reshape(3,7)[:,-1],np.arange(3)*V+np.argmax(diff,1))
        if o<2:
            codes=a[f'code{o}']
            assert np.isin(codes[2],[0,3,12,15]).all()
            assert np.all(codes[3]==codes[3,0])
            assert np.all(logic(codes[8:],select,d,o)==1)
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==60
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(60)):
        audit(i//3,D[i%3])
        print('verified',i,flush=True)
