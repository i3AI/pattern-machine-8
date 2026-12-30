from score import *
def factors(code,select,d,o):
    # Code has dimensions block and ring site. Endpoints are log-only offsets.
    masks=np.arange(4)[:,None]*(d+1)-d+np.arange(d)
    outputs=(code[:,masks,None]>>np.arange(4)&1)*2.-1.
    gates=(outputs[...,1::2]-outputs[...,::2])/2
    tags=select[None,:,:]*((np.arange(B)[:,None,None]//128+o)%2)
    f=np.where(tags==1,(gates[...,1]-gates[...,0])/2,gates.mean(3))
    f[:,:,0]=(outputs[:,:,0,2:].sum(2)-outputs[:,:,0,:2].sum(2))/4
    live=np.abs(gates[:,:,1:]).mean(3).prod(2)
    zeros=(f==0).sum(2)
    return np.stack([np.abs(f.prod(2)),live,zeros>=2,zeros==1,zeros==0,zeros],axis=-1)
def report():
    result={}
    for d in D:
        u=[]
        for k in range(20):
            a=load(k,d)
            row=[]
            for o in range(2):
                z=factors(a[f'code{o}'][0],a['select'],d,o)
                np.testing.assert_array_equal(z[:,:,0],logic(a[f'code{o}'][:1],a['select'],d,o)[0])
                row.append(z.mean(1))
            u.append(row)
        u=np.array(u)
        for q in (0,1):
            v=np.stack([u[:,q^(j%2),j*128:(j+1)*128] for j in range(3)],1)
            for w,x in [('init',v[:,0,0]),('all',v.mean((1,2))),('late',v[:,:,-32:].mean((1,2)))]:
                z={name:stat(x[:,i]) for i,name in enumerate(['corr','pass','blocked','one','clear','zeros'])}
                result[f'{d}-{q}-{w}']=z
                print(d,q,w,np.round(x.mean(0),4))
    (BASE/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':report()
