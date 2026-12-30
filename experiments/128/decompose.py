from score import *
def terms(i):
    a=load(i);x,kind,wire,signs,coin=world(i);n=x.shape[1];t=cut(i)
    result=[]
    for m in [0,10]:
        c=Agent(i,m);totals=np.zeros((2,4));prev_mask=None
        for l in range(0,t[6],512):
            j=np.searchsorted(t[1:],l,side='right')
            r=c.step(x[l:l+512],coin[l:l+512],wire[j])
            if j%2 and l>=t[j+1]-8192:
                seen=np.vstack([prev_mask[None,:],r[:-1,3]])[:,wire[j]>0].reshape(512,-1,2,1)
                f=r[:,1].reshape(512,-1,8)[:,:,4:].reshape(512,-1,2,2)
                y=x[l:l+512].reshape(512,-1,8)[:,:,4:].reshape(f.shape)
                parts=np.stack([(1-seen)*y*y,seen*(f-y)**2,(1-seen)*f*f,-2*(1-seen)*y*f],3)
                totals+=parts.mean((0,1,4))/48
            prev_mask=r[-1,3]
        q=np.hstack([np.arange(t[j]-8192,t[j],32)//32 for j in (2,4,6)])
        target=a['totals'][m,q,2:,0].sum(0)/(2*a['count'][q,2:].sum(0))
        np.testing.assert_allclose(totals.sum(1),target,atol=1e-11)
        result.append(np.vstack((totals,totals.mean(0))))
    return np.stack(result)
def main():
    vals={}
    for s in (0,1,2):
        vals[str(WIDTHS[s])]=np.stack([terms(i) for i in range(s,36,3)])
    vals['growth']=vals['128']-vals['16']
    out={}
    for width,value in vals.items():
        for m,name in enumerate(('Outside','Wire')):
            for j,kind in enumerate(('Quiet','Equal','Both')):
                row=[stat(x) for x in value[:,m,j,:].T]
                out[width+' '+name+' '+kind]=row
                if j==2 or width=='128':print(width,name,kind,*['%.5f [%.5f,%.5f]'%(v['mean'],v['lo'],v['hi']) for v in row],flush=True)
    (BASE/'decomposition.json').write_text(json.dumps(out,allow_nan=False)+'\n')
if __name__=='__main__':main()
