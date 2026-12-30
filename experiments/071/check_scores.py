from verify import *
import json
idx=np.random.default_rng(871).choice(16,(20000,16))
weights=np.stack([(idx==v).mean(1) for v in range(16)],1)
def confirm(x,row):
    q=np.quantile(weights@x,[.025,.975])
    check([x.mean(),*q,sum(x>0),np.median(x),min(x),87100+x.argmin()],row)
tab=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'extra.json').read_text())
for p,c in JOBS:
    k=c+str(p);q=tab[k];z=extra[k]
    records=[load(s,p,c) for s in SEEDS]
    expected={};curves=[]
    for i,r in enumerate(records):
        lim=r['limits'];signs=draw(int(r['seed']),p)['setting']
        periods=[np.arange(l,h) for l,h in zip(lim[:-1],lim[1:])]
        pos=dict(New=[1,2,4],Other=[5,6,7,9,10],A=[3,8,11],Back=[3,5,6,7,8,9,10,11])
        cuts=dict(Original=periods[0],Final=periods[-1],Quiet=np.arange(64,128),Lifetime=np.arange(N))
        for group,b in pos.items():
            for name,j in [('Early',slice(0,32)),('Late',slice(-128,None))]:
                cuts[group+name]=np.hstack([periods[l][j] for l in b])
        for name,t in cuts.items():
            x=r['loss'][t].mean(0)
            for a,label in enumerate(('Cost','Error','Energy')):
                check(x[:,a],q[name+label]['raw'][i])
            check((r['fork'][t]-r['loss'][t,0,0]).mean(),q[name+'Fork']['raw'][i])
        check(np.linalg.matrix_rank(r['P']),q['width'][i])
        counts=np.zeros((12,3))
        sources=np.zeros((N,6),int)
        class_id=np.zeros((N,6),int)
        for l,dests in enumerate(r['admitted']):
            end=(l+1)*32
            counts[np.searchsorted(lim,end-1,side='right')-1]+=dests>=0
            if dests[0]>=0:
                t=l*32
                sources[end:,dests[0]]=end
                ids=np.unique(signs[max(0,t-128):t])
                class_id[end:,dests[0]]=ids[0] if len(ids)==1 else -1
        check(counts,q['admissions'][i])
        used=sources[np.arange(N),r['selected'][:,0]]
        actual=class_id[np.arange(N),r['selected'][:,0]]
        back=cuts['OtherEarly']
        start=lim[np.searchsorted(lim,back,side='right')-1]
        check([(used[back]<start-128).mean(),(used[back]==0).mean(),counts[:,0].sum()],q['usage'][i])
        matched=[(actual[periods[l][:32]]==ORDER[l]).mean() for l in pos['Other']]
        check(matched,z['matches'][i])
        diff=r['loss'][:,0,0]-r['loss'][:,7,0]
        x,y=[sum(diff[periods[l][part]].sum() for l in pos['New'])/N for part in (slice(128),slice(128,None))]
        for field,value in zip(['Early','Rest','Familiar','Total','Match','Original'],[x,y,diff.mean()-x-y,diff.mean(),np.mean(matched),(used[cuts['AEarly']]==0).mean()]):
            check(value,z[field]['raw'][i])
        curves.append([np.mean([r['loss'][periods[l][:128],:,:2] for l in pos[key]],axis=0) for key in ['New','Other']])
    curve=np.mean(curves,axis=0).reshape(2,16,8,M,2).mean(2)
    check(curve,z['curve']);check(curve[1,:,:,0],q['curve'])
    for name,row in q.items():
        if type(row)!=dict:continue
        y=np.array(row['raw'])
        if name.endswith('Fork'):confirm(y,row['stats']);continue
        for m,v in row['stats'].items():confirm(y[:,NAMES.index(m)],v)
        for pair,v in row['diff'].items():
            l,a=pair.split('-');confirm(y[:,NAMES.index(l)]-y[:,NAMES.index(a)],v)
    y=np.array(q['ALateCost']['raw']);confirm(1.05*y[:,5]-y[:,0],q['tolerance'])
    for row in z.values():
        if type(row)==dict:confirm(np.array(row['raw']),row['stats'])
    print(k,'checked',flush=True)
