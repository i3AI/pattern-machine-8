from score import *
def decompose(i):
    s=load(i)
    b,r,d,w,_=s['spec'].T
    f=s['cases'][:,:,:8]
    p=s['label'][:,4,None]
    x,y,c=pairs.T
    a=f@x/8;h=f@y/8
    A=.8*p[:,0]*(a+h)-a*a-h*h
    I=interactions(f,p[:,0])
    R=np.mean((f-f@np.array([x,y,x*c,y*c]).T@np.array([x,y,x*c,y*c])/8)**2,-1)
    t=p*np.where(c>0,x,y)
    risk=np.mean(.9*(f-t)**2+.1*(f+t)**2,-1)
    np.testing.assert_allclose(1-A-I+R,risk,atol=1e-12)
    out={}
    for dist in [4,8]:
        for wait in [4,8]:
            v=[]
            for end in CUT[1::2]*64:
                j=(b<end)&(b>=end-32*64)&(d==dist)&(w==wait)
                if np.any(j):v.append(np.stack([m[:,j].mean(1) for m in [A,I,R,risk]]))
            out[f'{dist}/{wait}']=np.mean(v,axis=0)
    return out
def main():
    results={}
    for j in (0,1):
        allv=[decompose(i) for i in range(j,24,2)]
        table={}
        for k in allv[0]:
            v=np.stack([u[k] for u in allv])
            delta=v[:,:,0]-v[:,:,4]
            table[k]=dict(mean=v.mean(0).tolist(),diff=[stat(col) for col in delta.T])
            print(j,k,[(round(x['mean'],4),round(x['lo'],4),round(x['hi'],4)) for x in table[k]['diff']])
        results[['small','large'][j]]=table
    (BASE/'diagnosis.json').write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':main()
