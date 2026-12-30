from run import *
import json
PHASES=dict(All=(0,D),Before=(0,G),Early=(G,G+256),Hidden=(G,D),Late=(3072,D))
idx=np.random.default_rng(860).integers(16,size=(20000,16))
wt=np.eye(16)[idx].mean(1)
def summary(x):
    return [x.mean(),*np.percentile(wt@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def pairs(q,m):
    for j in range(4):
        for k in range(7+(q==1)):
            if k>j or (j==3 and k==2):yield j,k
    if m!='cost':yield 8,2
def score(d,c):
    rows=[load(seed,d,c) for seed in SEEDS]
    result={}
    for q,role in enumerate(ROLES):
        for met in METRICS:
            x=np.stack([r[met][q] for r in rows])
            tab=result[role+met]=dict(curve=x.mean(0).reshape(32,128,K).mean(1).T.tolist())
            for phase,(l,h) in PHASES.items():
                y=x[:,l:h].mean(1)
                diff={NAMES[k]+'-'+NAMES[j]:summary(y[:,k]-y[:,j]) for j,k in pairs(q,met)}
                tab[phase]=dict(mean=dict(zip(NAMES,y.mean(0))),diff=diff,raw=y.tolist())
    return result

def decisions(z):
    def test(role,m,p,left,right):
        d=z[role+m][p]['diff']
        if left+'-'+right in d:return d[left+'-'+right][1]>0
        return d[right+'-'+left][2]<0
    for name in NAMES[:4]:
        failures=[]
        for r in ROLES:
            for p in ('Hidden','All'):
                for alt in ['Idle','Random']+(['Silent'] if r=='Receiver' else [])+(['Fixed'] if p=='Hidden' else []):
                    if not test(r,'cost',p,alt,name):failures.append((r,p,alt))
        for alt in ['Silent','Fixed']:
            if not test('Receiver','both','Hidden',alt,name):failures.append(('both',alt))
        def dominates(alt):
            return all(test(r,m,p,alt,name) for r,m,p in [
                ('Receiver','cost','Hidden'),('Receiver','both','Hidden'),('Receiver','cost','All'),('Sender','cost','All')])
        print(name,failures,'beats Signed',name!='Signed' and dominates('Signed'),
              'beats Probe',name=='Surprise' and dominates('Probe'))
    print('Shadow vs Probe', [test(r,'both','Hidden','Probe','Shadow') for r in ROLES])

if __name__=='__main__':
    data={c+str(d):score(d,c) for d in WIDTHS for c in CASES}
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
    for key,z in data.items():
        print(key,*NAMES)
        for k in ('Sendercost','Receivercost','Receiverboth','Receivereffect'):
            print(k,*['%.5f'%x for x in z[k]['Hidden']['mean'].values()])
        decisions(z)
