from score import *
from reports.notebook import render,table,bars
Z=json.loads((BASE/'summary.json').read_text())
D=json.loads((BASE/'diagnosis.json').read_text())
def ci(a):
    return f"{a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]"
def num(a):
    return f"{a['mean']:.3f}"
def records(i):
    a=load(i);out=[];n=cfg(i)[1]
    for j in range(3):
        examples=[]
        for s,g in [(0,0),(4,0),(127,n//16-1)]:
            examples.append((s,g))
        for layout in range(2):
            err=(np.roll(a['pred'][j,layout,4,POS,:,0],-1,axis=1)-a['label'][j,:,:,3])**2
            t,g=np.unravel_index(err[4:].argmax(),err[4:].shape)
            examples.append((t+4,g))
        trials=[]
        for s,g in examples:
            e=(g+1)%(n//16)
            b=POS[s]
            vals=a['pred'][j,:,:,b,e,0]
            slopes=a['slopes'][j,:,:,s,g,:]
            trials.append(dict(b=int(b),r=int(g),lab=a['label'][j,s,g].tolist(),cur=int(a['stream'][j,b,e*16]),
                v=vals.tolist(),sl=slopes.astype(str).tolist()))
        out.append(trials)
    return dict(trials=out,t=a['live'].tolist(),x=a['livex'].tolist(),y=a['livey'].tolist(),p=a['livep'].tolist())
def main():
    rows=[];primary=[];hist=[];diag=[];live=[];growth=[];additional=[]
    for n in ['16','80']:
        z=Z[n]['scores']
        def both(label):return [z['Four later '+a][label] for a in ['Near','Far']]
        for m,name in enumerate(NAMES):
            rows.append([n,name,*[ci(y[m]) for k in ['mse','action'] for y in both(k)]])
            additional.append([n,name,*[num(y[m]) for k in ['short','sign','population','popSign','address'] for y in both(k)]])
        for layout in ['Near','Far']:
            for label in ['First entry','First later','Long entry','Long later','Return entry','Return later','Four all']:
                y=z[label+' '+layout]
                hist.append([n,layout,label,*[num(y['mse'][m]) for m in (0,2,4,6,7)],ci(y['action'][4])])
            for m in (0,1,2,3,5,6,7):
                y=z['Four later '+layout];a=y['saving'][m]
                primary.append([n,layout,NAMES[m],ci(a),a['wins'],round(a['median'],3),f"{a['worst']:.3f} · {a['seed']}",ci(y['control'][m])])
            for m in (4,6):
                g=D[n][layout]
                diag.append([n,layout,NAMES[m],*[num(g[k][m]) for k in ('bias','var','cov','centered','atMSE','atSign')]])
        for t in ('First','Text','Long','Ink','Return'):
            for m in (0,1):
                live.append([n,NAMES[m],t,*[num(Z[n]['live'][t+' '+g+' '+v][m]) for v in ('liveLoss','liveWrong') for g in ('all','listener','short')]])
    for layout in ['Near','Far']:
        y=Z['growth']['Four later '+layout]
        growth.append([layout,ci(y['saving'][2]),ci(y['saving'][3]),ci(y['saving'][7]),ci(y['action'][4])])
    def plot(key,title):
        return bars(title,[(l+' · '+NAMES[m],Z['80']['scores']['Four later '+l][key][m]['mean'],c) for l in ['Near','Far'] for m,c in [(4,'#006e6a'),(2,'#b84425'),(7,'#51666a')]],1 if key=='action' else 1.8,key=='action')
    render(BASE,plot('action','Goal reached · 80 sites'),dict(names=NAMES,runs=[records(i) for i in range(24)]),
        script=(BASE/'explore.js').read_text(),plot=plot('mse','Forecast error · 80 sites'),
        results=table(['Sites','Method','Near error','Far error','Near goal','Far goal'],rows),
        primary=table(['Sites','Layout','Against','Relay saving','Wins / 12','Median','Worst · world','Goal difference'],primary),
        additional=table(['Sites','Method','Short N','Short F','Sign N','Sign F','All N','All F','All sign N','All sign F','Address N','Address F'],additional),
        history=table(['Sites','Layout','Visit','L','Raw','Relay','Paired','Zero','Relay goal'],hist),
        growth=table(['Layout','Saving vs Raw','vs Private','vs Zero','Goal change'],growth),
        diagnosis=table(['Sites','Layout','Method','Offset²','Variance','Covariance','Centered error','At decisions','Sign error there'],diag),
        live=table(['Sites','Network','Visit','All','Listener','Short','All sign','Listener sign','Short sign'],live))
if __name__=='__main__':main()
