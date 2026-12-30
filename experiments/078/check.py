from score import *
from audit import eq
bootstrap=np.random.default_rng(878).integers(12,size=(20000,12))
weights=np.stack([(bootstrap==j).sum(1) for j in range(12)],1)
def verify(x,s):
    avg=(weights@x)/12
    eq(s,[np.mean(x),*np.quantile(avg,[.025,.975]),np.count_nonzero(x>0),np.quantile(x,.5),min(x),87800+int(np.argmin(x))])
def check(k,d,z,extra):
    for i,s in enumerate(SEEDS):
        r=read(s,k,d);a=world(s,k,d)
        ix=np.arange(N);time=12*(ix+1);mid=(ix//2048==1)
        first=np.zeros(N,bool)
        first[np.unique(r['obj'],return_index=True)[1]]=True
        new=r['visit']==1;rep=~new
        short=time<=np.r_[0,r['ends']][r['cur']]+6
        groups=[ix>=0,ix<2048,mid,ix>=4096,(ix//128==16),(ix//128==32),first&mid,new&mid,rep&mid,
                mid&(r['visit']>2),short&first&mid,~short&first&mid,first]
        diff=[]
        _,q,_=prepare(s,k,d)
        for v in range(2):
            scores=[]
            for j,w in enumerate(r['slow'][v,:,0]):
                h=slice(64*j,64*j+64)
                b=r['fast'][v,j,0]
                content=(np.polyval(b[1:4][::-1],r['sim'][h])[:,None]*r['mem'][h])
                local=b[0]*a['cue'][h];upper=b[4]*q[h]@w
                scores.append(np.stack([((a['opts'][h]@val[...,None])[...,0]).argmax(1) for val in [local+upper,local+content]],1))
            diff.append(r['reward'][v,:,0,None]-r['pay'][v,ix[:,None],np.concatenate(scores)])
        for (name,t),m in zip(z.items(),groups,strict=True):
            assert m.sum()==t['raw']['count'][i]>0
            if name in extra:eq(extra[name]['raw'][i],np.stack(diff)[:,m].mean(1))
            for field,x in [('hit',r['win']!=0),('work',r['work']),('energy',r['energy'])]:
                eq(x[m].mean(),t['raw'][field][i])
            n=12 if name not in ('Life','Start','AllFirst') else 10
            for v in range(2):
                payoff=r['pay'][v,ix[:,None],r['choice'][v,:,:n]]
                regret=np.max(r['pay'][v],1)[:,None]-payoff
                for f,u in [('gain',np.repeat(r['fast'][v,:,:6,4],B,axis=0)),('regret',regret),('reward',payoff),
                            ('mse',(r['pred'][v,:,:n]-payoff)**2)]:
                    eq(u[m].mean(0),t['raw'][f][i][v])
    pairs={m+n:(i,j) for i,m in enumerate(NAMES) for j,n in enumerate(NAMES)}
    for w,t in z.items():
        for f,x in t['raw'].items():eq(np.mean(x,0),t['means'][f])
        for world_id,kind in enumerate(['Shared','Private','Difference']):
            raw=np.asarray(t['raw']['regret'])
            for pair,st in t[kind].items():
                i,j=pairs[pair];gap=raw[:,:,j]-raw[:,:,i]
                verify(gap[:,world_id] if world_id<2 else gap[:,0]-gap[:,1],st)
    for w,t in extra.items():
        for i,j in np.ndindex((2,2)):verify(np.asarray(t['raw'])[:,i,j],t['stats'][i][j])
if __name__=='__main__':
    z=json.loads((BASE/'summary.json').read_text());x=json.loads((BASE/'diagnosis.json').read_text())
    for key,(k,d) in cases.items():
        check(k,d,z[key],x[key])
        print(key,'verified',flush=True)
