from score import *
from precheck import reference,close
def inputs(i,seed):
    k,n=cfg(i)
    x=np.empty((256,n))
    for r in range(n//16):
        g=np.random.default_rng([100000+k,r,108,seed])
        pi=np.random.default_rng([100000+k,r,20]).choice([-1.,1.],2)
        u=g.choice([-1.,1.],(276,16));t=np.arange(20,276)
        a=np.column_stack([np.where(u[t-6,14]>0,u[t-6,12],u[t-6,13]),u[t-2,4]])
        u[21:,[0,6]]=(a*pi*np.where(g.random((256,2))<.1,-1.,1.))[:-1]
        x[:,16*r:16*r+16]=u[20:]
    x[:,::16]=np.roll(x[:,::16],1,1)
    return x
def trajectories(i,s):
    # Batch the two trajectories and four fitted populations.
    x=np.stack([inputs(i,j) for j in (71,72)])
    n=x.shape[-1]
    weights=np.stack([s['snap'+str(m)][-1] for m in range(4)])
    w=np.split(weights,[n,n+n//2],axis=1)
    q=[v[:,:,:162].reshape(4,-1,2,9,9) for v in w]
    H=[[np.broadcast_to(v[:,:,a:a+9],(2,*v.shape[:2],9)) for a in (170,179)] for v in w]
    def update(l,t):
        u=H[l][-1].copy()
        u[:,:,:,5:]=np.roll(u[:,:,:,5:],1,axis=2)
        if l==0:u[:,:,:,0]=x[:,None,t]
        else:
            for k in range(4):u[:,:,:,k]=H[l-1][-2+k//2][:,:,k%2::2,4]
        if l<2:u[:,:,:,4]=H[l+1][-1][:,:,:,2*(t%2):2*(t%2)+2].reshape(2,4,-1)
        z=np.einsum('mnij,smnj->smni',q[l][:,:,0],u)
        z[:,:,:,0]=abs(z[:,:,:,0])
        y=np.einsum('mnij,smnj->smni',q[l][:,:,1],z)
        H[l].append(y)
    for t in range(256):
        update(0,t)
        if t%2:update(1,t//2)
        if t%4==3:update(2,t//4)
    if i in [0,1]:
        for m in range(4):
            for j in (0,1):
                p=reference(m,x[j,:65],weights[m],-1)[0]
                close(p,np.stack(H[0][2:66])[:,j,m,:,0]*w[0][m,:,162]+w[0][m,:,166],atol=1.e-9)
    actual=np.stack(H[0][-128:])[...,4].reshape(64,2,2,4,n//2,2).transpose(0,2,3,4,1,5).reshape(64,2,4,n//2,4)
    y=np.stack(H[1][-65:-1])[...,:4]
    return actual,y*w[1][:,:,162:166]+w[1][:,:,166:170]
def measures(a,p):
    avg=lambda y:y.mean((0,1,3,4))
    power=avg(a*a)
    cen=a-a.mean(0,keepdims=True)
    cp=p-p.mean(0,keepdims=True)
    return dict(power=power,own=avg((a-p)**2),other=avg((a[:,::-1]-p)**2),
        gap=avg((a[:,::-1]-p)**2)-avg((a-p)**2),
        offset=1-avg(cen**2)/power,divergence=.5*avg((a-a[:,::-1])**2)/power,
        variation=avg(cen**2),centered=avg((cen-cp)**2))
def main():
    out={}
    for j,n in enumerate(['16','80']):
        rows=[];actual=[];pred=[]
        for i in range(j,24,2):
            a,p=trajectories(i,load(i))
            rows.append(measures(a,p))
            actual.append(a);pred.append(p)
        out[n]={key:[stat(a) for a in np.stack([r[key] for r in rows]).T] for key in rows[0]}
        np.savez_compressed(BASE/f'twins{n}.npz',actual=actual,pred=pred)
        print(n,'Use (uncalibrated) Both Own Remove')
        for k,v in out[n].items():print(k,*[round(u['mean'],5) for u in v])
    (BASE/'diagnosis.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
