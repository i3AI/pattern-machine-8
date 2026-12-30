from run import *
import json
boot=np.random.default_rng(896).integers(12,size=(20000,12))
def stat(a):
    lo,hi=np.quantile(a[boot].mean(1),[.025,.975])
    return dict(mean=a.mean(),lo=lo,hi=hi,median=np.median(a),wins=int(sum(a>0)),worst=a.min(),seed=int(a.argmin()),values=a.tolist())
def group(w,key):
    return np.stack([[load(4*k+2*W.index(w)+o)[key] for o in (0,1)] for k in range(12)]).astype(float)
def section(a,j):
    l,r=CUT[j:j+2]
    return a[...,l:r,:]
def pack(w):
    a=group(w,'loss')
    null=group(w,'null')
    effect=group(w,'eff');state=group(w,'stat')
    num=np.full(NB,B);num[np.array(CUT[1:])-1]-=1
    mask=np.arange(NB)%192<128
    info=dict(guard=state[:,: ,4,:,:,3].sum()/(12*2*16*T),defect=effect[:,:,[0,1,2,3,5],:,:,5].max())
    # Average across paired orders within a seed. For natural streams the matching starting order
    # supplies both first and return visits. The other order supplies a single mid-lifetime exposure.
    for label,idx in [('far',[0]),('near',[6]),('other',[i for i in range(16) if i not in (0,6)]),('ring',list(range(16))),('text',None),('ink',None)]:
        def chunks(a):
            if idx is not None:return [section(a[...,idx],j).mean(1) for j in (0,2,4)]
            o=int(label=='ink')
            return [section(a[:,s],j) for s,j in [(o,1),(1-o,3),(o,5)]]
        v=chunks(a)
        def region(u,sel=slice(None)):
            w=u[:,:,sel,:]
            cnt=B*w.shape[2]-int(sel.stop is None)
            return w.mean(-1).sum(-1)/cnt
        m=np.stack([region(u) for u in v]).mean(0)
        gains=(1-m/m[:,6,None])*100
        allowed=NAMES if idx is not None else NAMES[:-1]
        def outcome(u):
            return stat((1-u[:,0]/u[:,6])*100)
        def curves(u):
            k=u.shape[2]//16
            return (u.mean((0,3)).reshape(8,16,k).sum(-1)/np.r_[[64*k]*15,64*k-1]).tolist()
        entry=dict(mse=m.mean(0).tolist(),gains={s:stat(gains[:,i]) for i,s in enumerate(allowed)},
                   diff={s:stat(gains[:,0]-gains[:,i]) for i,s in enumerate(allowed)},
                   visit={s:[outcome(region(u,sel)) for u in v] for s,sel in [('all',slice(None)),('early',slice(2)),('late',slice(-32,None))]},
                   curves=[curves(u) for u in v])
        if label in ('far','near'):
            n=np.stack([region(t) for t in chunks(null)]).mean(0)
            entry['null']=stat(100*(1-n[:,0]/n[:,1]))
            filt=state[:,:,0,:,idx[0],:2][:,:,mask]
            entry['gainRMS']=np.sqrt(filt[...,0].mean())
            entry['biasRMS']=np.sqrt((filt[...,1]**2).mean())
        info[label]=entry
        print(w,label,'Orth savings',*[round(entry['gains']['Orth'][k],3) for k in ['mean','lo','hi']])
        print('   means',np.round(gains.mean(0),3),'contrast lower',np.round([entry['diff'][s]['lo'] for s in allowed],3))
        print('   early+late return',*[round(entry['visit'][s][2]['mean'],2) for s in ('early','late')])
    e=effect[:,:,:,mask,:,:5].sum(3).mean(1)/(3*(128*56-1))
    info['intervention']=e.mean(0).tolist()
    info['tests']={k:stat(v) for k,v in [('selected',e[:,0,0,4]),('unused',e[:,0,1,4]),('difference',e[:,0,0,4]-e[:,0,1,4]),('short',e[:,0,2,4])]}
    def passed(label):
        r=info[label]
        tests=['Private','Fixed','Local','Parallel']+(['Linear'] if label=='far' else [])
        return all(r['diff'][s]['lo']>0 for s in tests) and r['gains']['Bypass']['lo']>0 and r['null']['lo']<=0 and info['tests']['difference' if label=='far' else 'short']['lo']>0
    info['passed']=[bool(passed(s)) for s in ['far','near']]
    print(info['passed'],'guard/defect',info['guard'],info['defect'],'flip',e[:,0].mean(0))
    return info
if __name__=='__main__':
    z={str(w):pack(w) for w in W}
    for s in ('far','near','text','ink'):
        z['grow-'+s]=stat(np.diff(np.array([z[str(w)][s]['gains']['Orth']['values'] for w in W]),axis=0)[0])
    (BASE/'summary.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
