from score import *
from audit import eq
def inspect(r,k,z,x,i):
    t=np.arange(N);mid=(t>=2048)&(t<4096)
    p=r['prev'];vis=r['visit'];cur=r['cur'];rep=p>=0
    masks=[t>=0,t<2048,mid,t>=4096,(t>=2048)&(t<2176),(t>=4096)&(t<4224),
           mid&rep,mid&~rep,mid&rep&(cur-p>k),mid&(vis>=3)]
    pay=r['pay'][t[:,None],r['choice']];eq(pay,r['reward'])
    true=np.r_[0,r['ends']]
    lo=true[np.maximum(p,0)];hi=true[p+1]
    got=[];aux=[]
    for j,arm in enumerate([0,1,2,3,0,0,0,0]):
        grid=np.r_[0,r['cuts']] if arm<2 else (true if arm==3 else np.arange(0,T,26))
        idx=r['slots'][:,arm]
        l=grid[np.maximum(0,idx-1)];h=grid[idx]
        cross=np.maximum(0,np.minimum(h,hi[:,None])-np.maximum(l,lo[:,None]))
        iou=cross/np.maximum(1,h-l+(hi-lo)[:,None]-cross)
        read=r['win'][:,j];chosen=(np.arange(k)==read[:,None])
        overlap=(iou*chosen).sum(1);got.append(overlap)
        if j<2:
            versions=np.searchsorted(r['ends'],(l+h)//2,side='right')
            stale=(chosen&(versions<p[:,None])&(r['ids'][versions]==r['ids'][cur,None])).any(1)
            keep=iou.max(1)
            aux.append([keep,overlap,keep==0,(keep>0)&(overlap==0),stale])
    for (name,tab),m in zip(z.items(),masks,strict=True):
        vals=[sum(m),r['pay'][m].max(1).mean()-pay[m].mean(0),pay[m].mean(0),np.mean((r['pred'][m]-pay[m])**2,0),
              np.mean(r['win'][m]!=-1,0),np.array(got)[:,m].mean(1),np.mean(r['work'][m]),np.mean(r['energy'][m])]
        for v,q in zip(vals,tab['raw'].values(),strict=True):eq(v,q[i])
    for m,name in zip([masks[6],masks[6]&~masks[8],masks[9],masks[8]],['Repeat','Near','Updated','Distant']):
        eq(np.asarray(aux)[:,:,m].mean(2).T,np.array(list(x['raw'][i][name].values())))
def check():
    Z=json.loads((BASE/'summary.json').read_text());X=json.loads((BASE/'diagnosis.json').read_text())
    samples=np.random.default_rng(877).choice(12,(20000,12))
    def verify(v,result):
        eq([v.mean(),*np.quantile(v[samples].mean(1),[.025,.975]),sum(v>0),np.median(v),min(v),87700+v.argmin()],result)
    for k in SIZES:
        for d,label in enumerate(DOM):
            key=label+str(k);z=Z[key];x=X[key]
            for i,s in enumerate(SEEDS):inspect(read(s,k,d),k,z,x,i)
            for w,m in x['means'].items():
                for j,v in m.items():eq(v,np.mean([r[w][j] for r in x['raw']],0))
            for name,tab in z.items():
                for metric,v in tab['raw'].items():eq(np.mean(v,axis=0),tab['means'][metric])
                a=np.array(tab['raw']['regret'])
                for lab,v in tab['stats'].items():verify(a[:,NAMES.index(lab)],v)
                for pair,v in tab['pairs'].items():
                    i,j=next((i,j) for i,m in enumerate(NAMES) for j,l in enumerate(NAMES) if m+l==pair)
                    verify(a[:,j]-a[:,i],v)
            def wins(w,m,limit=0):return bool(z[w]['pairs'][m][1]>limit)
            print(key,'Given',wins('Repeat','GivenLocal'),'Live',all(wins(w,'Live'+m) for w in ('Life','Repeat') for m in ('Local','Foreign')) and wins('Updated','LiveLocal'),
                  'new',wins('New','LiveLocal',-.05),'trust',[wins(w,'LiveTrust') for w in ('Life','New')],
                  'priority',[wins(w,'LiveRecent') for w in ('Life','Distant')],'group',[wins(w,'LiveClock') for w in ('Life','Repeat')],
                  'early',[wins(w,'LiveLocal') for w in ('EarlyChange','EarlyReturn')],'old',[wins(w,'OldLocal') for w in ('Change','Return')])
            print('Old and flag',np.round([z[w]['pairs'][p][:3] for w,p in [('Change','OldLocal'),('Return','OldLocal'),('Life','LiveFlag'),('New','LiveTrust')]],4))
if __name__=='__main__':check()
