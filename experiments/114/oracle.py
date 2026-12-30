"""Exploratory after scoring. Population losses at learned bases, without new training."""
from score import *
from precheck import independent,close
def optimum(theta,T):
    n=len(theta)+2
    v=np.eye(n);coeff=[]
    A=basis(theta)
    for sl in layers(n):
        theta0=theta[sl,None]
        target=A[sl]@T
        l=v[::2];r=v[1::2]
        coeff.append(np.stack([(target*l).sum(1),(target*r).sum(1)],1))
        v=np.cos(theta0)*l+np.sin(theta0)*r
    return np.column_stack([np.concatenate(coeff+[v@T@v.T]),np.zeros(n),np.r_[theta,0,0]])
def risk(w,T,F):
    n=len(w);v,A=independent(np.eye(n),w)
    b=w[:,2]@A
    D=(v-w[:,2])@A-T.T
    return [.36+((D**2).sum()+b@b)/n,.36+(((D@F.T)**2).sum()+((F@b)**2).sum())/2]
def calc(i):
    n=cfg(i)[1];a=load(i);k=rng(i,20)
    theta=k.uniform(np.pi/6,np.pi/3,n-2)*k.choice([-1,1],n-2)
    H=basis(theta);F=H[-2:];D=np.zeros((n,n))
    for j,s in enumerate(layers(n)):
        ix=np.arange(n)[s];D[ix,ix]=.8*(-1)**j
    D[-2,-1]=-.8;D[-1,-2]=.8
    T=H.T@D@H;close(T@T.T,.64*np.eye(n))
    close(risk(optimum(theta,T),T,F),[.36,.36])
    out=[]
    for m in range(8):
        row=[]
        for t in [192,208,224,240,255]:
            w=a['maps'][m,t];ideal=optimum(w[:-2,3],T)
            root=w.copy();root[-2:]=ideal[-2:]
            current=risk(w,T,F);best=risk(ideal,T,F);limited=risk(root,T,F)
            assert best[0]<=limited[0]+1e-9 and limited[0]<=current[0]+1e-9
            C=basis(w[:-2,3])[-2:]
            same=(C*F).sum(1)
            close(abs(ideal[-2,1]),.8*abs(np.prod(same)))
            row.append([*current,*limited,*best,np.prod(same)**2])
        out.append(np.mean(row,axis=0))
    return out
def main():
    z={}
    for j,n in enumerate(['8','32','128']):
        v=np.array([calc(i) for i in range(j,36,3)])
        z[n]={}
        for m,name in enumerate(NAMES[:8]):
            r=v[:,m];z[n][name]={k:stat(b) for k,b in zip(['live','top','root','root top','all','all top','product','root saving','all saving'],[*r.T,r[:,1]-r[:,3],r[:,1]-r[:,5]])}
            if m in (0,3,5,7):print(n,name,v[:,m].mean(0).round(4))
    (BASE/'oracle.json').write_text(json.dumps(z,separators=(',',':'))+'\n')
if __name__=='__main__':main()
