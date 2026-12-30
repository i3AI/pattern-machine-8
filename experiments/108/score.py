from run import *
import json
draws=np.random.default_rng(918).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
STATS=['incoming','without','change','direct','trace','actual','removed','sent']
VISITS=['First','Text','Long','Ink','Return']
def detail(a):
    data={}
    for idx,visit in enumerate(VISITS):
        l,h=CUT[idx:idx+2]
        for win,start,end in [('entry',l,l+1),('early',l+1,l+8),('late',h-32,h),('all',l,h)]:
            count=(end-start)*64-int(end==h)
            row={}
            for source,key,alt in [('loss','mse','altloss'),('wrong','sign','altwrong')]:
                z=a[source][:,start:end].astype(float)
                for j,(g,sl) in enumerate(zip(['far','short','all'],[slice(0,None,16),slice(6,None,16),slice(None)])):
                    name=g+' '+key
                    row[name]=z[:,:,sl].mean(2).sum(1)/count
                    if win=='late':
                        vals=a[alt][:,idx*32:idx*32+32,:,j].sum(1)/count
                        for level in range(2):
                            row[name+' cut'+str(level)]=(vals[:,level]-row[name])[:6-level]
            z=a['stats'][:,start:end].sum(1)
            for lev in range(2):
                q=z[:6-lev,lev]
                for col,name in enumerate(STATS):
                    row[name+str(lev)]=q[:,col+1]/q[:,0]
                row['local saving'+str(lev)]=row['incoming'+str(lev)]-row['actual'+str(lev)]
            data[visit+' '+win]=row
    for win in ('entry','early','late','all'):
        data['Four '+win]={key:.5*(v+data['Return '+win][key]) for key,v in data['First '+win].items()}
    data['Life']={g+' '+k:a[src][:,:,sl].mean(2).sum(1)/(T-5) for g,sl in zip(['far','short','all'],[slice(0,None,16),slice(6,None,16),slice(None)]) for k,src in [('mse','loss'),('sign','wrong')]}
    for t,row in data.items():
        for k in ['far mse','short mse','all mse']:
            y=row[k]
            row[k+' gain']=y-y[0]
            row[k+' other']=np.array([y[0]-y[1],y[2]-y[1],y[0]-y[3],y[1]-y[3],y[7]-y[5]])
    return data
def summarize(t):
    return {label:{k:[stat(v) for v in a.T] for k,a in tab.items()} for label,tab in t.items()}
def main():
    results={};by=[]
    for j,n in enumerate(['16','80']):
        z=[detail(load(i)) for i in range(j,24,2)]
        table={label:{key:np.stack([a[label][key] for a in z]) for key in row} for label,row in z[0].items()}
        results[n]=summarize(table);by.append(table)
    results['growth']=summarize({k:{key:by[1][k][key]-v for key,v in by[0][k].items()} for k in ['Four late','Long late']})
    (BASE/'summary.json').write_text(json.dumps(results,separators=(',',':'),allow_nan=False)+'\n')
    for n in results:
        print(n,*NAMES)
        for w in ['Four late','Long late','Text all','Ink all','Life']:
            if w not in results[n]:continue
            for key in (['far mse','short mse','far mse cut0','far mse cut1','actual0','incoming0','direct0','trace0'] if w.endswith('late') else ['all mse']):
                print(w,key,*[round(v['mean'],5) for v in results[n][w][key]])
if __name__=='__main__':main()
