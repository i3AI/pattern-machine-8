from record import *
windows={'Before':(8,12),'All':(12,32),'Changed':(22,32),'Early':(22,23),'Late':(27,32)}
labels=['Store3','Queue3','Store12','Queue12']
schedules=['Stagger','Together']
rng=np.random.default_rng(891)
P=np.eye(16)[rng.integers(16,size=(20000,16))].mean(1)
def stat(v):
    return [v.mean(),*np.percentile(P@v,[2.5,97.5]),int(sum(v>0)),np.median(v),v.min(),int(SEEDS[v.argmin()])]
pairs=[(0,k) for k in range(1,14)]+[(j,q) for j in [1,2,4,5,7,8] for q in [j%3+9,12]]
def key(j,q):return NAMES[j]+'_'+NAMES[q]
def group(i):
    cases=[data(j) for j in range(i*4,i*4+4)]
    return {k:np.concatenate([c[k] for c in cases]) for k in cases[0]}
def scores(a):
    out={}
    for metric in ['cost','effect','both','power','disagreement','source','old','fresh']:
        x=a['spread' if metric=='disagreement' else metric]
        q=32-x.shape[1]
        m={}
        for name,(l,r) in windows.items():
            if l<q:continue
            avg=x[:,l-q:r-q].mean(1)
            if metric=='disagreement':avg/=a['power'][:,l:r].mean(1)
            fields=dict(mean=avg.mean(0).tolist(),raw=avg.tolist())
            if metric in ['cost','effect','both']:
                fields.update({key(j,k):stat(avg[:,k]-avg[:,j]) for j,k in pairs})
            m[name]=fields
        m['line']=(x if metric!='disagreement' else x/a['power']).mean(0).tolist()
        out[metric]=m
    return out
def summarize():
    out={}
    for j,label in enumerate(labels):
        row={name:scores(group(2*j+p)) for p,name in enumerate(schedules)}
        def diff(schedule):
            x=np.array(row[schedule]['cost']['Changed']['raw'])
            return x[:,12,None]-x
        delta=diff('Stagger')-diff('Together')
        row['contrast']=[stat(x) for x in delta.T]
        out[label]=row
    return out
if __name__=='__main__':
    z=summarize()
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
    for k,row in z.items():
        print(k)
        for q in schedules:
            v=row[q]['cost']
            print(q,'Changed',np.round(v['Changed']['mean'],4))
            print('Effect vs Idle',*[np.round(v[w]['Effect_Idle'][:3],4) for w in ['All','Changed','Early','Late']])
            print('Peers vs Next',np.round(v['Changed']['Effect_Next'][:3],4))
        print('contrast',np.round(row['contrast'][0][:3],4))
