from score import *
from reports.notebook import render,table
Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=[('Tone' if d else 'Motion')+f' · {k*3//4}' for k,d in cases.values()]
ink='#122e38';teal='#006e6a';red='#b84425';blue='#596b97'
def line(x,y,b,c,w=1):
    return f'<path d="M{x} {y}H{b}" stroke="{c}" stroke-width="{w}"/>'
def label(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
def chart(rank=False):
    title='Is a single direction enough?' if rank else 'Does revising a past lesson help?'
    scale=1510 if rank else 2310
    x=lambda v:(361 if rank else 314)+scale*v
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="348" viewBox="0 0 540 348" role="img"><title>{title}</title><rect width="540" height="348" rx="8" fill="#edf3ef"/><g font-family="Arial,sans-serif" fill="{ink}">'+label(16,31,title,20)
    for j,title0 in enumerate(['First choice','Whole life']):
        u=20+190*j
        s+=line(u,57,u+20,[red,teal][j],8)+label(u+28,62,title0,16)
    for v in ([-.15,-.1,-.05,0,.05,.1] if rank else [-.08,-.04,0,.04,.08]):
        c=ink if v==0 else '#bacdc9'
        s+=f'<path d="M{x(v)} 78V287" stroke="{c}"/>'+label(x(v),307,f'{v:.2f}',14,'middle')
    for i,(key,name) in enumerate(zip(cases,labels)):
        y=104+52*i;s+=label(112,y+5,name,15,'end')
        for j,period in enumerate(['First','Life']):
            v,l,h=Z[key][period]['Linked']['PartWhole' if rank else 'PartNow'][:3];cy=y-8+16*j
            s+=line(x(0),cy,x(v),[red,teal][j],12)+line(x(l),cy,x(h),ink,1.3)
            for a in (l,h):s+=f'<path d="M{x(a)} {cy-4}v8" stroke="{ink}"/>'
    return s+label(270,333,'Part minus Whole · payoff per choice' if rank else 'Part minus Now · payoff per choice',16,'middle')+'</g></svg>'
def ci(v):return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
rows=[]
for w in ['First','Life','Short','Long','Updated','EarlyChange','EarlyReturn','Return']:
    for i,j in pairs:
        if w in ('Short','Long','Updated','EarlyChange','EarlyReturn','Return') and (i,j) not in [(0,1),(0,3),(0,6),(1,6),(0,10)]:continue
        rows.append([w+' · '+NAMES[i]+' over '+NAMES[j]]+[ci(v[w]['Linked'][name(i,j)]) for v in Z.values()])
    if w in ('First','Life'):
        rows.append([w+' · Uniform contrast · Difference']+[ci(v[w]['Difference']['PartUniform']) for v in Z.values()])
    if w=='Life':
        for i in [0,1,2,3,4,5,7,8]:
            rows.append(['Private · '+NAMES[i]+' over Dual']+[ci(v[w]['Private'][name(i,6)]) for v in Z.values()])
main=table(['Window and comparison']+labels,rows)
def diag_examples(record,filename):
    with np.load(BASE/'diagnostic'/filename) as raw:
        diag=dict(raw)
        for ex in record['Linked']:
            t=ex['t'];opt=np.array(ex['opt'])
            for i,c in enumerate([0,1,1]):
                f,h,p=np.split(diag['weights'][t//64,i],[6,294])
                code=np.array(ex['issued'][c]);m=opt@ex['mem']
                v=p.reshape(4,36)@code
                port=int(diag['port'][i,t]);s=ex['sim']
                y=(opt@ex['cue'])*f[0]+m*(f[1]+s*f[2]+s*s*f[3])+opt@(code@h.reshape(36,8))*f[4]+v[port]*f[5]*(opt@ex['reading'][port])
                assert y.argmax()==diag['choice'][i,t] and abs(y.max()-diag['pred'][i,t])<1.e-8
                ex['port'].append(port);ex['choice'].append(int(y.argmax()));ex['pred'].append(y.tolist());ex['beta'].append(v.tolist())
                ex['issued'].append(code.tolist());ex['teach'].append(diag['target'][i,t].tolist())
    return record
detail='';examples=[];coll=[]
for key,(k,d) in cases.items():
    rows=[]
    for w,z in Z[key].items():
        u=z['means']
        for j,cond in enumerate(('Linked','Private')):
            rows.append([cond+' · '+w,sum(z['raw']['count']),f"{u['work']:.3f}",f"{u['energy']:.2f}"]+
                [f"{u['regret'][j][i]:.4f} / {u['payoff'][j][i]:.4f} / {u['mse'][j][i]:.4f}" for i in range(13)])
        if w in ('First','Life'):
            coll.append([labels[len(examples)],w,f"{u['coverage']:.2%}"]+[f"{u['changed'][j]:.1%} / {u['overlap'][j]:.3f} / {p:.1%} / {q:.1%}" for j,(p,q) in enumerate(u['pairs'])])
    detail+='<details><summary>'+labels[len(examples)]+' families</summary>'+table(['Period','Count','Work','Energy']+NAMES,rows)
    detail+=table(['Period']+NAMES[:12],[[cond+' · '+w]+[f"{a:.1%}" for a in z['means']['hit'][j]] for w,z in Z[key].items() for j,cond in enumerate(['Linked','Private'])])+'</details>'
    examples.append([diag_examples(json.loads((BASE/'examples'/path(s,k,d).with_suffix('.json').name).read_text()),path(s,k,d).name) for s in SEEDS])
diagnostic=table(['Window and comparison']+labels,[[w+' · '+text]+[ci(v[w][cmp]) for v in D.values()] for w in ('Life','First','Updated') for text,cmp in [('Part over centered','PartCenter'),('Whole over centered','WholeCenter'),('Whole over original','WholeNow'),('Centered Part over original','CenterPartNow'),('Centered Whole over original','CenterWholeNow')]])
group=table(['Setting','Period','Available','Part','Whole','Fixed'],coll)
def options(a):return ''.join(f'<option value="{i}">{s}</option>' for i,s in enumerate(a))
rawnames=NAMES[:12]+['Force '+str(i+1) for i in range(4)]+['Part centered','Whole centered','Whole original']
render(BASE,chart(),dict(examples=examples,names=rawnames),alt=chart(True),main=main,detail=detail,diagnostic=diagnostic,group=group,settings=options(labels),seeds=options(SEEDS))
