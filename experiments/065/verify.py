"""Independent physical and statistical replay from the random draws."""
from run import *
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
class Fit:
    def __init__(self,batch,p,q):
        self.gram=np.zeros(batch+(p+1,p+1));self.cross=np.zeros(batch+(p+1,q))
        self.w=self.cross.copy()
    def issue(self,x):
        return x@self.w[...,1:,:]+self.w[...,:1,:]
    def update(self,x,y):
        u=np.concatenate([np.ones_like(x[...,:1]),x],-1)
        self.gram=.9*self.gram+u.swapaxes(-1,-2)@u
        self.cross=.9*self.cross+u.swapaxes(-1,-2)@y
        l=np.linalg.cholesky(self.gram+np.eye(u.shape[-1]))
        self.w=np.linalg.solve(l.swapaxes(-1,-2),np.linalg.solve(l,self.cross))
def commands(p,b):
    choices=np.array([0,-1,1])
    out=choices[((p[...,None]+.8*choices-b[...,None])**2).argmin(-1)]
    out[...,-1,:]=0
    return out
def physics(seed,d,c):
    r=draws(seed,d)
    M=r['mix'].T.copy()
    v,w=r['init'].copy()
    x=np.empty((D,2*d));y=np.empty((D,d));twins={}
    for t in range(D):
        if c=='Drift':
            v=.98*v+np.sqrt(1-.98**2)*r['eps'][t,0]
        else:
            a,b=np.cos(.65),np.sin(.65)
            v,w=.995*(a*v-b*w)+np.sqrt(1-.995**2)*r['eps'][t,0],.995*(b*v+a*w)+np.sqrt(1-.995**2)*r['eps'][t,1]
        if r['event'][t]:
            i,j=r['pair'][t];a,b=np.cos(r['angle'][t]),np.sin(r['angle'][t])
            P=np.eye(d);P[i,i]=P[j,j]=a;P[i,j]=-b;P[j,i]=b
            q=P@v
            Q=P.T@M[:d]
            if G<=t<H:
                check(q@M[:d],v@Q)
                # Mirror uses the Sensor mapping and counter-rotated physical pushes.
                effects=np.stack([Q,M[:d],P@Q])
                pulses=r['noise'][t]+r['sign'][t]*effects
                check(pulses[1],pulses[2])
                twins[t]=(np.stack([v,q,v])@r['panel'].T+r['ny'][t],pulses)
            if r['sensor'][t]:M[:d]=Q
            else:v=q;w=P@w
        x[t]=np.concatenate([v,r['nuisance'][t]])@M+r['nx'][t]
        y[t]=r['panel']@v+r['ny'][t]
        r['noise'][t]+=r['sign'][t]*M[:d]
    return dict(x=x,y=y,change=r['noise'],twins=twins,**{k:r[k] for k in ['goal','event','sensor','pair','random','sign']})
def verify(seeds,d,c):
    m=len(seeds)
    rows=[load(s,d,c) for s in seeds]
    data=[physics(s,d,c) for s in seeds]
    for seed,row,r in zip(seeds,rows,data):
        assert seed==row['seed'] and d==row['d'] and c==row['c']
        for key in ['event','pair','sensor','goal','y']:check(row[key],r[key])
        check(row['fork'],np.flatnonzero(r['event'][G:H])+G)
        check(row['times'],np.union1d(TIMES,row['fork']))
        check(row['x'],r['x'][row['times']])
    x,y,goal,random,sign=[np.stack([r[k] for r in data]) for k in ['x','y','goal','random','sign']]
    last=np.full((m,7,d),-1)
    val=np.zeros((m,D+2,7,d))
    columns=np.zeros((m,7,d,2*d))
    forecast=np.zeros((m,D,K,d))
    reader=Fit((m,7),d,d);direct=Fit((m,),2*d,d);clock=Fit((m,3,d),2,1)
    for t0 in range(0,D,B):
        js=slice(t0,t0+B)
        for t in range(t0,t0+B):
            pre=(columns@x[:,t,None,:,None])[...,0]
            expected=clock.w[...,0,0]+clock.w[...,1,0]*val[:,t+1,:3]+clock.w[...,2,0]*val[:,t,:3]
            expected[:,1]=val[:,t+1,1]
            pick=np.full((m,7),t%d)
            if t>=d:
                diff=abs(pre[:,:3]-expected)
                diff[:,2]=diff[:,2,(np.arange(d)-1)%d]
                pick[:,:3]=np.argmax(diff,2) if t%4 else np.argmax(t-last[:,:3],2)
                pick[:,4]=random[:,t];pick[:,6]=-2
                if t>=G:pick[:,5]=-1
            assert np.array_equal(pick,np.stack([r['pick'][t] for r in rows]))
            active=(pick[...,None]==np.arange(d))|(pick[...,None]==-2)
            delta=np.stack([r['change'][t] for r in data])
            u,i,j=np.where(active)
            columns[u,i,j]=delta[u,j]/sign[u,t,None]
            last[u,i,j]=t
            val[:,t+2]=(columns@x[:,t,None,:,None])[...,0]
            for z,r in enumerate(data):
                row=rows[z]
                if t in TIMES or t in r['twins']:
                    a=row['times'].searchsorted(t)
                    check(row['pre'][a],pre[z]);check(row['prior'][a],expected[z]);check(row['code'][a],val[z,t+2])
                if t not in r['twins']:continue
                h=row['fork'].searchsorted(t)
                targets,pulses=r['twins'][t]
                code=np.where(active[z],(pulses@x[z,t])[:,None]/sign[z,t],pre[z])
                p=np.zeros((3,K,d))
                p[:,:7]=np.einsum('bji,jik->bjk',code,reader.w[z,:,1:])+reader.w[z,:,0]
                p[:,7]=x[z,t]@direct.w[z,1:]+direct.w[z,0]
                check(p[:2],row['branches'][h]);check(p[1],p[2])
                check(targets[:2],row['target'][h]);check(targets[0],targets[2])
                fact=int(not r['sensor'][t])
                check(targets[fact],y[z,t]);check(p[fact],row['pred'][a])
                cmd=commands(p,goal[z,t])
                check(cmd[:2],row['act'][h]);check(cmd[1],cmd[2])
                miss=~active[z][:,r['pair'][t]].any(1)
                check(p[1,:7][miss],p[0,:7][miss])
        current=val[:,t0+2:t0+B+2].swapaxes(1,2)
        forecast[:,js,:7]=reader.issue(current).swapaxes(1,2)
        forecast[:,js,7]=direct.issue(x[:,js])
        lag=np.stack([val[:,t0+1:t0+B+1,:3],val[:,js,:3]],-1)
        clock.update(lag.transpose(0,2,3,1,4),current[:,:3].swapaxes(2,3)[...,None])
        if t0<G or t0>=H:
            reader.update(current,y[:,None,js])
            direct.update(x[:,js],y[:,js])
    cmds=commands(forecast,goal[:,:,None])
    for i,row in enumerate(rows):
        check(forecast[i,row['times']],row['pred'])
        check(cmds[i],row['cmd'])
        check(row['loss'][:,:,0],((forecast[i]-y[i,:,None])**2).mean(2))
        check(row['loss'][:,:,1],((y[i,:,None]+.8*cmds[i]-goal[i,:,None])**2).mean(2))
if __name__=='__main__':
    d,c=jobs(int(sys.argv[1]))
    for j in range(0,16,4):verify(SEEDS[j:j+4],d,c)
    print(c,d,'checked')
