from score import *
from reports.notebook import render,table
from pm8.motor import BlockFit

data=json.loads((BASE/'summary.json').read_text())
rows={c+str(n):select(data,n,c) for n in WIDTHS for c in CASES}
labels={c+str(n):c+' · '+str(n) for n in WIDTHS for c in CASES}
teal,red,ink,blue='#006e6a','#b84425','#122e38','#55768e'


def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def text(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'


def plot(trade=False):
    title='When does adding local evidence help?' if trade else 'Does the other world’s prediction help?'
    s=svg(525,300,title)+text(15,29,title,19)
    x=lambda v:(331 if trade else 167)+820*v
    for i in (range(-2,2) if trade else range(0,4)):
        p=x(i/10)
        s+=line(f'M{p} 45V255','#82958e' if not i else '#c3d2ce')+text(p,277,f'{i/10:.1f}',14,'middle')
    for j,(key,row) in enumerate(rows.items()):
        y=72+51*j
        s+=text(11,y+4,labels[key],14)
        for b,color,offset in [(0,teal,-10),(1,red,10)]:
            if trade:a=row[TESTS[b]+'cost']['Related']['Late']['diff']['Relay-Joint']
            else:a=row['Unfamiliarcost'][REGIMES[b]]['Late']['diff']['Local-Relay']
            v,l,h=map(x,a[:3])
            top=y+offset
            s+=line(f'M{x(0)} {top}H{v}',color,12)
            s+=line(f'M{l} {top}H{h}m0 -4v8M{l} {top-4}v8',ink,1.5)
            s+=text(514,top+4,f'{a[0]:+.3f}',14,'end')
    return s+'</g></svg>'


def trace():
    s=svg(996,436,'Cost over time for unfamiliar cues in related worlds')
    for j,(key,row) in enumerate(rows.items()):
        x=48+j%2*493
        y=175+j//2*215
        s+=text(x,y-139,labels[key],18)
        s+=f'<rect x="{x+312}" y="{y-123}" width="104" height="123" fill="#f6dfcb"/>'
        for v in [.4,.5,.6,.7]:
            yy=y-(v-.35)*300
            s+=line(f'M{x} {yy}h416','#cad9d3')+text(x-6,yy+4,v,13,'end')
        for i in range(5):s+=text(x+104*i,y+18,1024*i,13,'middle')
        for idx,color in [(2,ink),(8,blue),(0,red),(1,teal)]:
            vals=row['Unfamiliarcost']['Related']['curve'][idx]
            pts=' '.join(f'{x+(i+.5)*13},{y-(v-.35)*300:.2f}' for i,v in enumerate(vals))
            dash='stroke-dasharray="6 4"' if idx==8 else ''
            s+=f'<polyline points="{pts}" stroke="{color}" stroke-width="2.4" fill="none" {dash}/>'
    return s+'</g></svg>'


def sample(seed,n,r):
    a=load(seed,n,r)
    # Reconstruct the messages available at each sampled decision, before either fit sees its own block.
    eye=np.eye(P)
    net=[[BlockFit(P,n),BlockFit(P,n)] for w in CASES]
    samples=[[],[]]
    for t in range(0,D,B):
        for w in range(2):
            for j,time in enumerate(TIMES):
                if not t<=time<t+B:continue
                q=a['ids'][w,:,time]
                stop=t+B*w
                peer,plain=[f.predict(eye[q]) for f in net[1-w]]
                own=net[w][0].predict(eye[q])
                np.testing.assert_allclose(own,a['slope'][w,:,j,2],atol=1e-9)
                tab=net[1-w][0].predict(eye)
                wrong=tab[(q+1)%P]
                prior=np.unique(a['ids'][w,0,:t])
                near=np.zeros_like(own)
                if len(prior):
                    nearest=prior[np.linalg.norm(tab[prior][None]-peer[:,None],axis=-1).argmin(1)]
                    near=net[w][0].predict(eye[nearest])
                np.testing.assert_allclose(near,a['slope'][w,:,j,6],atol=1e-9)
                before=lambda v,u:(a['ids'][v,0,:u]==q[:,None]).sum(1)
                item=dict(time=time,q=q,peer=peer,plain=plain,wrong=wrong,own=own,
                          localCount=before(w,t),peerCount=before(1-w,stop),latent=a['vectors'][w,q],
                          cmd=a['cmd'][w,time],goal=.7*a['goal'][w,time],act=a['act'][w,:,time],
                          base=a['base'][w,time],previous=a['previous'][w,j])
                item.update({k:a[k][w,:,j] for k in ['pred','alt','slope','out']})
                samples[w].append({k:v.tolist() if hasattr(v,'tolist') else v for k,v in item.items()})
            sl=slice(t,t+B)
            x=eye[a['ids'][w,0,sl]]
            y=a['y'][w,sl]
            net[w][0].observe(x,a['cmd'][w,sl]*(y-a['base'][w,sl]))
            net[w][1].observe(x,y)
    return samples


def interval(a):
    v,l,h=a[:3]
    return f'{v:+.5f} [{l:+.5f}, {h:+.5f}]'
def report_stat(a):
    return [interval(a),f'{a[3]}/20',f'{a[4]:+.5f}',f'{a[5]:+.5f}',a[6]]
def details(r,t):
    summary=table(['Receiver','Measure','Window',*NAMES],
        [[labels[key],m,p,*[f'{v[i]:.5f}' if i in v else '—' for i in NAMES]]
         for key,row in rows.items() for m in METRICS for p in PHASES for v in [row[t+m][r][p]['mean']]])
    return summary+table(['Receiver','Measure','Window','Contrast','Difference [95% interval]','Positive','Median','Worst','Seed'],
        [[labels[key],m,p,i.replace('-',' − '),*report_stat(v)]
         for key,row in rows.items() for m in METRICS for p in PHASES for i,v in row[t+m][r][p]['diff'].items()])
def comparison():
    return table(['Receiver','Cue','Relay','Joint','Local','Near','Idle','Latent','Local − Relay [95% interval]'],
          [[labels[key],t,*[f"{a['mean'][x]:.4f}" for x in ['Relay','Joint','Local','Near','Idle','Latent']],
            interval(a['diff']['Local-Relay'])]
           for key,row in rows.items() for t in TESTS[::-1] for a in [row[t+'cost']['Related']['Late']]])
def interaction():
    return table(['Receiver','Cue','Measure','Window','Method','Extra savings [95% interval]','Positive','Median','Worst','Seed'],
        [[labels[key],t,m,p,i,*report_stat(v)] for key,row in rows.items() for t in TESTS for m in METRICS
         for p in PHASES for i,v in row[t+m][p].items()])
def forecast():
    return table(['Receiver','Relay','Joint','Local','Passive','Blind','Wrong','Latent'],
        [[labels[key],*[f'{a[x]:.5f}' for x in ['Relay','Joint','Local','Passive','Blind','Wrong','Latent']]]
          for key,row in rows.items() for a in [row['Unfamiliarforecast']['Related']['Late']['mean']]])


records={key:{} for key in rows}
for n in WIDTHS:
    for seed in SEEDS:
        for r in REGIMES:
            for c,items in zip(CASES,sample(seed,n,r)):
                records[c+str(n)].setdefault(seed,{})[r]=items
render(BASE,plot(),dict(names=NAMES,labels=labels,records=records),trade=plot(True),trace=trace(),
       comparison=comparison(),interaction=interaction(),forecast=forecast(),
       **{r+t:details(r,t) for r in REGIMES for t in TESTS})
