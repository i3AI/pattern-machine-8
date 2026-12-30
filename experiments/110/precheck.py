from run import *
from numpy.testing import assert_allclose as close,assert_array_equal as equal
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('prior',BASE.parent/'105'/'run.py')
prior=module_from_spec(spec);spec.loader.exec_module(prior)
def compare(i):
    k,n=cfg(i);raw,v=world(i);dist,f,var=plan(i,raw)
    fire=np.zeros((256,n),'u1')
    for start in (512*B,CUT[2]*B):
        d=int(dist[start]);sl=slice(start,start+256)
        a=raw[start:start+257];args=(v,dist[sl],f[sl],var[sl])
        t=np.array([0,1,63,64,65,127,128,129,191,192])
        replay=np.zeros(1,'i1')
        for m in range(5):
            x,p,s,act,snap=live(m,a,*args,replay,t+1)
            if m==0:replay=act
            fore,saved=prior.train(3,x,v,fire,t)
            equal(p,fore)
            if m not in (2,4):
                z=prior.ask(3,saved,*prior.question(x,t,d,4))
                close(s[t],z[:,:,[1,4]],rtol=1e-11,atol=1e-11)
            if m==2:equal(act[64:],replay[:-64])
            if m==4:equal(a,x)
            if m==0:
                for u in [0,64,65,128]:
                    b=a.copy();b[u,16-d::16]*=-1;b[u,17-d::16]*=-1
                    b[u+1:]*=-1
                    # Alter all exogenous samples after u and substitute later random plans.
                    g=f[sl].copy();g[u+1:,:,0]*=-1
                    _,pp,ss,aa,_=live(0,b,v,dist[sl],g,var[sl],replay,t+1)
                    equal(ss[:u+1],s[:u+1]);equal(aa[:u+1],act[:u+1]);equal(pp[:u],p[:u])
    hist,_=common(i,0);w=snap[-1].copy();w[:,164:]=0
    p,a,c=probe(hist,w);states=[]
    for j,row in enumerate(hist):
        if j in PROBES:states.append(w.copy())
        u=w[:,164:].copy();u[:,0]=row
        u[:,5:]=np.roll(u[:,5:],1,axis=0)
        mat=w[:,:162].reshape(n,2,9,9)
        z=np.einsum('nij,nj->ni',mat[:,0],u);z[:,0]=abs(z[:,0])
        w[:,164:]=np.einsum('nij,nj->ni',mat[:,1],z)
        close(w[:,164]*w[:,162]+w[:,163],p[j],atol=1e-11)
    for q,r in [(2,c[:,:,None]),(4,a)]:
        z=prior.ask(3,np.stack(states),*prior.question(hist,PROBES,4,q))
        close(z[:,:,[1,4] if q==4 else [1]],r,atol=1e-11)
    print('Verified',n,'both distances, chronology, updates, masking, replay and frozen queries',flush=True)
if __name__=='__main__':
    for i in (0,1):compare(i)
