from score import *
def decompose(a):
    f=a['pred'][[0,2],:,:,64:,:,0]
    y=a['stream'][[0,2],None,None,65:,::16].astype(float)
    p=f-f.mean(axis=3,keepdims=True);t=y-y.mean(axis=3,keepdims=True)
    bias=(f-y).mean(3)**2
    vy=(t*t).mean(3);vp=(p*p).mean(3);cov=(t*p).mean(3)
    risk=vy+vp-2*cov
    np.testing.assert_allclose(bias+risk,((f-y)**2).mean(3),atol=1e-13)
    moments=POS[4:]-64
    ae=f[:,:,:,moments];ay=y[:,:,:,moments]
    return np.stack([v.mean((0,3)) for v in [bias,vp,cov,risk,((ae-ay)**2).mean(3),((ae>=0)!=(ay>=0)).mean(3)]],-1)
def main():
    out={}
    for j,n in enumerate(('16','80')):
        data=np.array([decompose(load(i)) for i in range(j,24,2)])
        out[n]={}
        for label,v in zip(['Near','Far','Difference'],[data[:,0],data[:,1],data[:,1]-data[:,0]]):
            out[n][label]=summarize(dict(zip(['bias','var','cov','centered','atMSE','atSign'],np.moveaxis(v,-1,0))))
            print(n,label,'Relay',v[:,4].mean(0).round(4),'Paired',v[:,6].mean(0).round(4))
    (BASE/'diagnosis.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
