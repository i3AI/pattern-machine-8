"""Exploratory. Divide total savings vs zero into true target directions and remainder."""
from score import *
def rows(i):
    a=load(i);x,_=world(i);t=cut(i);out=[]
    for j in CONTROL:
        v=t[j+1];s=slice((v-8192)//32,v//32);y=x[v-8191:v+0];Q=frames(i,j)[1]
        allgain=(np.square(y).sum()-a['loss'][:,s].sum(1))/len(y)
        signal=(np.square(y@Q.T).sum()-a['axes'][:,s].sum((1,2)))/len(y)
        out.append(np.stack([signal,allgain-signal,allgain,allgain/x.shape[1]]))
    return np.stack(out)
def main():
    z={}
    for s,n in enumerate((8,32,128)):
        values=np.array([rows(i) for i in range(s,36,3)])
        z[n]={VISITS[v]:{name:{k:stat(values[:,j,b,m]) for b,k in enumerate(['effects','other','total','sensor'])} for m,name in enumerate(NAMES)} for j,v in enumerate(CONTROL)}
        for v in ['A','B','Delay','Over']:
            print(n,v,*[tuple(round(a[k],5) for k in ('mean','lo','hi')) for a in z[n][v]['Align'].values()],flush=True)
    (BASE/'zero.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
