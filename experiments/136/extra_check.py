"""Additional checks for feedback, history and signal generation."""
from precheck import *
def check(i):
    a=load(i);n=cfg(i)[1]
    for j in range(2):
        late,d,pol,H=layout(i,j)
        assert (late.reshape(-1,2).sum(1)==1).all()
        signs=rng(i,910+j).choice([-1.,1.],size=(1025,n//16))
        for u in range(n//4):
            start=int(not late[u])
            eq(H[:,u],signs[start:start+1024,u//4])
        if j:
            old=layout(i,0)
            eq(late,~old[0]);eq(d,-old[1])
        ix=cut(i)[11+j]//1024
        # Independent count of observations by subregion, all periods.
        flipped=np.vstack((np.zeros(n//4,bool),H[1:]!=H[:-1]))
        for group in range(8):
            present=np.sum((flipped==(group>=4)) & (late==(group%4>=2)),1)*2048
            eq(a['score'][ix:ix+1024,:,group,4],np.repeat(present[:,None],9,1))
    assert ((a['picks']>=0)&(a['picks']<=1024)).all()

def perturb():
    n=16;A=System(0);B=System(0)
    ids=np.arange(1024,dtype=np.int32)
    q=np.zeros((1024,9,n,12));p=np.zeros_like(q)
    times=0
    for l,(x,c,g,truth) in zip(range(258),link(0,0)):
        A.step(x,c,g,truth,ids,q)
        y=x.copy();y[A.buf[:,3]==0]*=-1
        B.step(y,c,g,-truth,ids,p)
        sel=[0,1,2,3,4,5,6,8]
        eq(np.delete(q[:,sel],2,3),np.delete(p[:,sel],2,3))
        eq(A.state,B.state);eq(A.full,B.full);eq(A.links,B.links);eq(A.cv[sel],B.cv[sel])
        if l>=128:times+=np.count_nonzero(q[:,0,:,4]!=q[:,1,:,4])
    A.close();B.close()
    assert times>0
    print('Unseen values and labels changed through two live releases, paired forecasts unchanged.')

if __name__=='__main__':
    perturb()
    for i in range(36):check(i)
    print('All sign schedules and exposures checked.')
