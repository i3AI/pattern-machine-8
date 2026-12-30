from run import *
import json
draws=np.random.default_rng(921).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def probe_data(i,a,j):
    x,ties=common(i,j);t=PROBES
    first,second,c=x[t,12::16],x[t,13::16],x[t,14::16]
    y=np.roll(x[t+7,::16],-1,axis=1)
    mult=y*np.where(c>0,first,second)
    A=a['source'][:,j];C=a['cue'][:,j];g=goal(i)
    u,v=np.moveaxis(A,-1,0)
    addr=np.where(abs(u)==abs(v),ties[:,:,0],abs(u)<abs(v))
    slope=np.where(addr,v,u)
    z=np.where(slope==0,ties[:,:,1],np.sign(slope)*g)
    sel=c<0
    answer=np.where(sel==addr,z,np.where(sel,second,first))*mult
    cue=np.where(C==0,ties[:,:,2],np.sign(C)*g)
    reply=np.where(cue>0,first,second)*mult
    return dict(x=first,y=second,c=c,target=y,mult=mult,addr=addr,z=z,answer=answer,good=(answer==g),
        cue=cue,response=reply,hit=(reply==g),inform=first!=second,correct=addr==sel)
def detail(i):
    a=load(i);raw,_=world(i);dist,f,var=plan(i,raw)
    rows={}
    for j,name in enumerate(VISITS):
        r=probe_data(i,a,j)
        avg=lambda z:z.mean((1,2))
        q=dict(source=avg(r['good']),address=avg(r['correct']),cue=avg(r['hit']),inform=r['hit'][:,r['inform']].mean(1))
        for col,label in enumerate(['far','short','all']):
            q[label]=a['commonLoss'][:,j,col];q[label+' sign']=a['commonWrong'][:,j,col]
        x,_=common(i,j)
        selected=np.where(x[58:-7,14::16]>0,x[58:-7,12::16],x[58:-7,13::16])
        align=np.roll(selected*polarity(i)==goal(i),1,axis=1)
        err=(a['listener'][:,j]-x[65:,::16])**2
        q['aligned']=err[:,align].mean(1);q['opposed']=err[:,~align].mean(1)
        rows['Check '+name]=q
    t=np.flatnonzero(dist)
    address,sign=np.moveaxis(a['action'],-1,0)
    n=raw.shape[1];e=16*np.arange(1,1+n//16);b=t[:,None];d=dist[b]
    selected=raw[b,e-2]<0
    value=raw[b,e-d+selected]
    correct=address==selected
    effect=np.concatenate((np.where(correct,sign,value),value[None]))*f[t,:,6]
    goals=np.tile(f[t,:,0],(6,1,1))
    for name,l,h in zip(VISITS,np.r_[0,POINTS[:-1]]//64,POINTS//64):
        active=name in ('First','Long','Return')
        windows=[('whole',l,h)]
        if active:windows.extend([('early',l,l+128),('late',h-128,h)])
        for tag,lo,hi in windows:
            k=(hi-lo)*64-int(hi in CUT[1:]);q={}
            for idx,key in enumerate(('far','short','all')):
                q[key]=a['loss'][:,lo:hi,idx].sum(1)/k
                q[key+' sign']=a['wrong'][:,lo:hi,idx].sum(1)/k
            if active:
                ok=(t>=lo*64)&(t<hi*64)
                q['success']=avg((effect==goals)[:,ok])
                q['margin']=q['success']-.7
                q['address']=avg(correct[:,ok]);q['sign if selected']=avg((sign*f[t,:,6]==goals[:5])[:,ok])
                strength=a['strength'][:,ok];rev=a['rev'][:,ok]
                bounded=np.minimum(1.,strength)
                q['bounded']=avg(bounded)
                q['saturated']=avg(strength>=1)
                q['reversal']=avg(rev)
                if tag=='whole':
                    # Omit the last partial block. Compute covariance within
                    # each section, averaging those estimates within a world.
                    def blocks(z):
                        return z[:,:-int(ok.sum()%64)].reshape(5,hi-lo-1,64,-1).mean(2)
                    u=blocks(bounded)[:,:-1];v=blocks(rev)[:,1:]
                    q['lag']=((u-u.mean(1,keepdims=True))*(v-v.mean(1,keepdims=True))).mean((1,2))
                    greedy=np.where(rev,-sign[:,ok],sign[:,ok])
                    hit=(greedy*f[t[ok],:,6]==goals[:5,ok])
                    cond=correct[:,ok]
                    def cm(z):return (z*cond).sum(1)/cond.sum(1)
                    q['overturn']=(cm(hit*rev)-cm(hit)*cm(rev)).mean(1)
                q['command error']=a['targetLoss'][:,lo:hi].sum(1)/ok.sum()
                q['command miss']=a['targetWrong'][:,lo:hi].sum(1)/ok.sum()
            rows[name+' '+tag]=q
    for label,row in rows.items():
        for key,z in list(row.items()):
            row['diff '+key]=z-z[0]
    return rows
def main():
    by=[]
    for j in range(2):
        rows=[detail(i) for i in range(j,24,2)]
        by.append({w:{k:np.stack([a[w][k] for a in rows]) for k in r} for w,r in rows[0].items()})
    by.append({w:{key:by[1][w][key]-a for key,a in r0.items()} for w,r0 in by[0].items()})
    z={}
    for name,t in zip(('16','80','growth'),by):
        z[name]={w:{key:[stat(v) for v in arr.T] for key,arr in row.items()} for w,row in t.items()}
        print(name,*NAMES)
        for w in ('First late','First whole','Long whole','Return late','Check Practice','Check First','Check Return'):
            for key in (['success','far','short','reversal']+(['lag','overturn'] if 'whole' in w else []) if not w.startswith('Check') else ['inform','source','far','aligned','opposed']):
                print(w,key,*[round(a['mean'],5) for a in z[name][w][key]])
    (BASE/'summary.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
