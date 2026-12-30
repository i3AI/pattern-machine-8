from run import *
import copy
def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-10)
def check(i):
    x,k,temp,coin=world(i);n=x.shape[1];t=cut(i)
    for j in (1,3,5):
        v=(np.abs(x[t[j]:t[j+1],::2])-.55)/.45*temp
        close(v[:,:n//4],np.repeat(v[:,:1],n//4,1))
        close(v[1:,n//4:],(-1 if j==3 else 1)*v[:-1,:n//4])
    for m in range(10):
        a=Agent(i,m);other=copy.deepcopy(a);different=copy.deepcopy(a)
        first,second=old.Cascade(i),old.Cascade(i)
        for l in [0,512]:
            data=x[l:l+512];coins=coin[l:l+512]
            r=a.step(data,coins)
            u,z,p,bid,mask,low,raw,risk,err=r.transpose(1,0,2)
            close(mask[:,::2]+mask[:,1::2],1.)
            close(mask[:,::2],coins<.5+.25*np.sign(bid[:,::2]-bid[:,1::2]))
            close(p,np.clip(raw,-1.,1.))
            close(err,.25*(data-p)**2*mask)
            corrupt=data.copy();corrupt[mask==0]=np.nan
            np.testing.assert_array_equal(other.step(corrupt,coins),r)
            np.testing.assert_array_equal(other.state,a.state)
            for orig,changed in zip(a.trees,other.trees):
                for key in ['W','cv','T','last','cov','prev']:
                    np.testing.assert_array_equal(getattr(orig,key),getattr(changed,key))
            if l==0:
                v=data.copy();v[236:]=-.79
                q=different.step(v,coins)
                close(q[:236],r[:236]);close(q[236,:8],r[236,:8])
                close(r[0,:4],0)
            comp=np.where(mask,data,0 if m==7 else p)
            r2=np.where(mask,data**2 if m==5 else err,0 if m==7 else np.clip(risk,0,1) if m==6 else bid)
            close(u[1:],comp[:-1]);close(z[1:],r2[:-1])
            close(a.state[:n],comp[-1]);close(a.state[n:2*n],r2[-1])
            for j,(c,input_,output,forecast) in enumerate([(first,u,comp,raw),(second,z,r2,risk)]):
                if j and m in (1,2,3,8,9):continue
                d=np.ascontiguousarray(np.vstack((input_,output[-1])))
                preds=c.step(d,[])[0]
                close(preds[0],forecast)
                if j:close(low,preds[1].clip(0,1))
                for key in ['W','cv','T','last','cov','prev']:
                    close(getattr(c,key),getattr(a.trees[j],key))
    print(n,'chronology, budget, hidden replacement, 122 equivalence and geometry passed',flush=True)
if __name__=='__main__':
    for i in range(3):check(i)
