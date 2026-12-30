from score import *
from precheck import wire,simulate_direct,close
def recalc(a):
    # Rebuild observed outcomes for each possible action from the factual flip.
    x,y,c,z,_=a['label'].transpose(3,0,1,2)
    effect=(z*np.where(c>0,x,y))[:,None,None]
    left=c[:,None,None]>0
    l,r=np.moveaxis(a['slopes'],-1,0)
    total=0.
    for g in [-1,1]:
        for tie in [False,True]:
            choose=np.where(abs(l)==abs(r),tie,abs(l)>abs(r))
            for coin in [-1,1]:
                s=np.where(choose,l,r)
                u=np.where(s==0,coin,np.sign(s)*g)
                vx=np.where(choose,u,x[:,None,None])
                vy=np.where(choose,y[:,None,None],u)
                total=total+.125*(effect*np.where(left,vx,vy)==g)
    close(total,actions(a)[0])
    return total
def independent(i):
    a=load(i);k,n=cfg(i)
    assert a['pred'].shape==(3,2,8,2048,n//16,2)
    for key in ('pred','slopes','loss','wrong','cuep'):
        np.testing.assert_array_equal(a[key][:,0,:2],a[key][:,1,:2])
    for donor in range(2):
        x,_=world(i,donor)
        np.testing.assert_array_equal(x[a['live']][:,SAMPLE],a['livex'][donor])
        np.testing.assert_array_equal(x[a['live']+1][:,SAMPLE],a['livey'][donor])
        for j,d in enumerate((4,8,4)):
            l,h=CUT[2*j:2*j+2]*64
            t=np.arange(l+d+2,h-1)
            for r in range(n//16):
                e=r*16+16
                pol=np.random.default_rng([98000+k,r,20]).choice([-1.,1.],2)
                g=np.random.default_rng([98000+donor*1000+k,r,2*j])
                g.choice([-1.,1.],(h-l+20,16))
                flip=np.where(g.random((h-l,2))<.1,-1,1)
                src=np.stack([x[t-d-2,e-d+(x[t-d-2,e-2]<0)],x[t-2,e-12]],1)
                np.testing.assert_array_equal(x[(t+1)[:,None],[e%n,e-10]],src*pol*flip[t-l])
    for j,d in enumerate((4,8,4)):
        x,pi=probe(i,j,63)
        np.testing.assert_array_equal(x,a['stream'][j])
        t=POS-d-2
        for r in range(n//16):
            e=16*r+16
            lab=np.column_stack([x[t,e-d],x[t,e-d+1],x[t,e-2],x[POS+1,e%n],np.repeat(pi[r,0],len(t))])
            np.testing.assert_array_equal(lab,a['label'][j,:,r])
        # Independent uncentered alignments via explicit sum of paired outer products.
        if i<2:
            ox=probe(i,j,62)[0][:-1]
            pair=a['snap'][:,j]
            signals=[roll(z,ox)[1][64:,:,5:] for z in pair]
            L,D=a['F'][:,j]
            for idx,(u,v) in enumerate([(L[:,:,:8],D[:,:,:8]),(L,D),
                (L,D[:,:,np.random.default_rng([98000+k,n,j,64]).permutation(40)]),
                tuple(w.transpose(1,2,0) for w in signals)]):
                cov=np.einsum('nik,njk->nij',u,v)
                q,s,p=np.linalg.svd(cov)
                close(s,a['spec'][j,idx],atol=1e-10)
                close(q@p,a['mat'][j,idx],atol=5e-8)
            for h in range(2):
                for m,turn in enumerate((np.broadcast_to(np.eye(4),(n,4,4)),*a['mat'][j],np.zeros((n,4,4))),2):
                    state,edge=wire(pair,h,turn)
                    p,hist=simulate_direct(state,edge,x[:192])
                    close(p[:,::16],a['pred'][j,h,m,:192,:,0],atol=1e-12)
                    close(p[:,6::16],a['pred'][j,h,m,:192,:,1],atol=1e-12)
                    close(p[:,14],a['cuep'][j,h,m,:192],atol=1e-12)
                    close(((p-x[1:193])**2).reshape(3,-1).sum(1),a['loss'][j,h,m,:3])
                    for q in [0,5,9]:
                        b=POS[q];buf=np.zeros((d+3,n));buf[0]=x[t[q]]
                        buf[0,16-d::16]=buf[0,17-d::16]=0
                        for col in range(2):
                            def y(v):
                                buf[0,16-d+col::16]=v
                                return simulate_direct(state,edge,buf,hist[t[q]-1])[0][-1,::16]
                            eps=1e-7
                            slope=(y(eps)-y(-eps))/(2*eps);y(0)
                            close(np.roll(slope,-1),a['slopes'][j,h,m,q,:,col],atol=1e-7)
    act=recalc(a)
    return np.stack([(a['pred'][[0,2],:,:,64:,:,0]-a['stream'][[0,2],None,None,65:,::16])**2],axis=-1).mean((0,3,4,5)),act[[0,2],:,:,4:].mean((0,3,4))
def main():
    z=json.loads((BASE/'summary.json').read_text())
    draw=np.random.default_rng(917).choice(12,(20000,12))
    def check(a,v):
        close(a,v['values'],atol=1e-12)
        close([a.mean(),*np.percentile(a[draw].mean(1),[2.5,97.5])],[v[k] for k in ('mean','lo','hi')],atol=1e-12)
        assert (a>0).sum()==v['wins']
    size=[]
    for j,n in enumerate(['16','80']):
        q=np.array([independent(i) for i in range(j,24,2)])
        size.append(q)
        for h,layout in enumerate(['Near','Far']):
            v=z[n]['scores']['Four later '+layout]
            for m in range(8):
                check(q[:,0,h,m],v['mse'][m])
                check(q[:,1,h,m],v['action'][m])
                check(q[:,0,h,m]-q[:,0,h,4],v['saving'][m])
    dx=size[1]-size[0]
    for h,layout in enumerate(['Near','Far']):
        check(dx[:,0,h,2]-dx[:,0,h,4],z['growth']['Four later '+layout]['saving'][2])
    print('All action simulations, labels, forecasts, paired primary intervals and size changes verified')
if __name__=='__main__':main()
