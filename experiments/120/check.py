"""Recompute examples via dense synthesis, issued losses and paired estimates."""
from precheck import *
import json

def verify(i):
    a=load(i);x,w=world(i);n=len(w);t=cut(i)
    assert len(a['time'])==50 and a['examples'].shape==(9,50,n)
    close(a['input'],x[a['time']]);close(a['target'],x[a['time']+1])
    close(a['boundary'][0],a['boundary'][2])
    assert a['identity'].max()<1e-10 and a['oneIdentity']<1e-10
    # Two independent flat rules are rerun in the exact replay. Recheck untrained forecasts here.
    close(a['examples'][:,:2],0)
    for m in range(6):
        T=a['sampleT'][m];order=orders(i,m)
        close(T@T.swapaxes(-1,-2),np.broadcast_to(np.eye(2),(*T.shape[:-2],2,2)))
        close(T[:,:,1]@T[:,:,2].swapaxes(-1,-2),0.)
        if m==4:close(a['motion'][m],0)
        mask=np.ones((len(x)-1)//32,bool);mask[t[1:]//32-1]=False
        close(a['levels'][m,mask].sum(-1),a['loss'][m,mask])
        for j,at in enumerate(a['time']):
            b=at//32;h=b*32;v=j//5;idx=order[v];dist=at%32
            p,q,u,F=predict(x[h:h+32,idx],T[j],a['sampleW'][m,j],a['memory'][m,j])
            close(p[dist],a['examples'][m,j,idx]);close(q[dist],a['cutexamples'][m,j,idx])
            if m==0 and at%512==0:
                close(p[0],a['boundary'][0,at//512,idx]);close(u,a['boundary'][1,at//512,idx])
            err=p-x[h+1:h+33,idx];close(np.sum(err**2),np.sum(a['levels'][m,b]))
            keep=31 if not mask[b] else 32
            for name,pred in [('',p),('cut',q)]:
                error=pred[:keep]-x[h+1:h+keep+1,idx]
                close((error**2).sum(),a[name+'loss'][m,b])
                if v in CONTROL:
                    Q=frames(i,v)[1][:,idx]
                    close(((Q@error.T)**2).sum(1),a[name+'axes'][m,b,:len(Q)])
    ret=[]
    for j in (0,2,9):
        h=t[j+1];sl=slice(h//32-256,h//32);Q=frames(i,j)[1]
        y=x[h-8191:h:512]
        z=a['boundary'][:,h//512-16:h//512]-y
        loss=np.square(np.einsum('ctn,kn->ctk',z,Q)).mean((1,2))
        val=lambda name:a[name+'axes'][:,sl,:len(Q)].mean(2).sum(1)/8191
        e=val('')
        ret.append(dict(top=e,**{'cut top':val('cut')-e[:6],'diff top':e-e[0],'twist':loss[1:2]-loss[0]}))
    return ret
def main():
    values=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(924).choice(12,size=(20000,12))
    for s,n in enumerate((8,32,128)):
        v=[verify(i) for i in range(s,36,3)]
        for t,w in enumerate(['A late','B late','Over late']):
            for key in v[0][t]:
                for m,st in enumerate(values[str(n)][w][key]):
                    a=np.array([row[t][key][m] for row in v])
                    close(st['values'],a)
                    close([st['lo'],st['hi']],np.quantile(a[ids].mean(1),[.025,.975]))
                    close([st['mean'],st['median'],st['worst']],[a.mean(),np.median(a),a.min()])
                    assert st['wins']==sum(a>0)
        print(n,'all examples, charges, interventions and primary intervals verified',flush=True)
if __name__=='__main__':main()
