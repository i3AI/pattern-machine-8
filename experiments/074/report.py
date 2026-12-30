from geometry import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
X=json.loads((BASE/'extra.json').read_text())
cases={name+str(n):f'{name} · {n}' for n in SIZES for name in DOM}
teal,red,blue,ink='#006e6a','#b84425','#536f94','#122e38'
def tx(x,y,t,size=15,anc='start',col=ink):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anc}" fill="{col}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none"/>'
def fig(alt=False):
    title='Which direction gets the strongest signal?' if alt else 'Same controls, new sensors'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 348" width="550" height="348" role="img"><title>{title}</title><rect width="550" height="348" fill="#edf3ef" rx="10"/><g font-family="Helvetica,Arial,sans-serif">'+tx(16,30,title,20)
    names=['Round','Gram','Project' if alt else 'Forward']
    for j,(name,col) in enumerate(zip(names,[teal,red,blue])):
        x=38+158*j
        s+=ln(f'M{x} 54h24',col,6)+tx(x+33,59,name)
    if not alt:
        x=lambda a:113+10.6*a
        for t in range(0,41,10):
            s+=ln(f'M{x(t)} 74V286','#c2d5d1')+tx(x(t),306,t,14,'middle')
        for i,(key,title) in enumerate(cases.items()):
            a=Z[key]['Change']['stats'];y=98+i*54
            s+=tx(102,y+6,title,15,'end')
            for j,(name,col) in enumerate(zip(names,[teal,red,blue])):
                q=a[name];v=y+(j-1)*13
                s+=ln(f'M113 {v}H{x(q[0])}',col,10)+ln(f'M{x(q[1])} {v-4}v8m0 -4H{x(q[2])}m0 -4v8',ink,1.5)
        s+=tx(275,334,'Regret saved against First during change (%)',16,'middle')
    else:
        y=lambda a:279-4.8*a
        for t in range(0,41,10):
            s+=ln(f'M66 {y(t)}H524','#bed0cc')+tx(57,y(t)+5,str(t)+'%',14,'end')
        for j,(name,col) in enumerate(zip(names,[teal,red,blue])):
            q=X['Tone64']['stats']
            for l,v in enumerate([q['base'+name],q['rot'+name]]):
                x=174+232*l+48*(j-1)
                s+=ln(f'M{x} 279V{y(v[0])}',col,32)+ln(f'M{x-4} {y(v[1])}h8m-4 0V{y(v[2])}m-4 0h8',ink,1.5)
        s+=tx(174,300,'Original gains',15,'middle')+tx(406,300,'Rotated gains',15,'middle')+tx(275,332,'Regret saved · Tone, 64 arrivals · matched history',15,'middle')
    return s+'</g></svg>'
def interval(a):
    return f'{a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}]'
def cols(h,labels,fn):
    return table([h,*cases.values()],[[v,*[fn(k,j) for k in cases]] for j,v in enumerate(labels)])
def tables():
    planned=cols('Regret saved · %',NAMES,lambda k,j:interval(Z[k]['Change']['stats'][NAMES[j]]))
    geom=cols('Same memories · %',['Round · original','Gram · original','Project · original','Round · rotated','Gram · rotated','Project · rotated'],lambda k,j:interval(X[k]['stats'][['base','rot'][j//3]+['Round','Gram','Project'][j%3]]))
    paths=cols('Informative requests · %',['Round kept','Round correct','Round wrong','Gram correct','Forward correct','Broken correct','Full correct'],lambda k,j:f"{Z[k]['Useful']['means'][['kept','hit','false','hit','hit','hit','hit'][j]][[0,0,0,2,1,10,8][j]]:.1f}")
    keys=list(Z['Tone16'])[2:]
    details=cols('Round · %',keys,lambda k,j:interval(Z[k][keys[j]]['stats']['Round']))
    details+=cols('Round advantage · pp',NAMES[1:13],lambda k,j:interval(Z[k]['Change']['vs'][NAMES[j+1]]))
    details+=cols('Lifetime advantage · pp',['Gram','Count','Random'],lambda k,j:interval(Z[k]['Life']['vs'][['Gram','Count','Random'][j]]))
    details+=cols('Old · %',['Change','Return'],lambda k,j:interval(Z[k][['Change','Return'][j]]['stats']['Old']))
    details+=cols('Payoff / forecast MSE',NAMES,lambda k,j:' / '.join(f"{Z[k]['Change']['means'][q][j]:.3f}" for q in ['payoff','mse']))
    return dict(planned=planned,geom=geom,paths=paths,details=details)
def examples(s,n,d):
    r=read(s,n,d);a=draw(s,n,d)
    with np.load(BASE/'geometry'/path(s,n,d).name) as f:ex=dict(f)
    angles=np.random.default_rng([s,n,d,74,2]).uniform(-np.pi,np.pi,1024)
    ix=np.arange(1024,2048);ids=a['requested'];signal=a['signal'];cmd=a['commands'];reward=all_options(a)
    w=r['win'];u=ids[ix];use=signal[ix];held=r['keep'][ix,0,u]
    gain=ex['reward'][:,0,1]-ex['reward'][:,1,1]
    def first(cond):return ix[np.flatnonzero(cond)[0]]
    picks=[('New sensors',first(use&(w[ix,0]==u)&(w[ix,1]!=u))),
           ('Strongest rotation win',1024+np.argmax(gain)),('Strongest rotation loss',1024+np.argmin(gain)),
           ('Discarded',first(use&~held)),('Independent payoff',first(~use&(w[ix,0]>=0))),
           ('Highest regret',ix[np.argmax(reward[ix].max(1)-r['reward'][ix,0])]),
           ('Before change',986),('First change',1024),('First return',2048),('Late return',2891)]
    samples=[]
    for label,t in picks:
        b=t//64;g=slice(b*64,(b+1)*64);mid=16<=b<32
        obs=contacts(s,n,d,b,ids[g],angles[(b-16)*64:(b-15)*64] if mid else None)
        probes,sensors,alternate=[v[t%64] for v in obs]
        broken=contacts(s,n,d,b,ids[g])[2][t%64] if mid else sensors[-1]
        true=ids[t]
        keep=[(np.flatnonzero(v)+1).tolist() for v in r['keep'][t]]
        keep+= [[],[],keep[0]]
        win=w[t].astype(int).tolist()+[-1,-1,int(w[t,0])]
        design=features(a['tag'][t:t+1],r['forecast'][t:t+1])[0]
        def calc(j,beta):
            return cmd[t]@a['x'][t,j]*(design[j]@beta) if j>=0 else np.zeros(8)
        values=[calc(win[i],r['rw'][b,i]) for i in range(11)]+[cmd[t]@r['fw'][b],np.zeros(8),calc(win[0],r['rw'][16,0]) if b>=16 else np.zeros(8)]
        choices=r['choice'][t].tolist()
        np.testing.assert_allclose(np.max(values,axis=1),r['pred'][t],atol=1e-9)
        sims=[r['sim'][t,j].astype(float).tolist() if j>=0 else [] for j in [0,1,2,3,4,5,0,0,0,-1,6,-1,-1,0]]
        if mid:
            idx=np.array(keep[0])-1
            enc=maps3(probes[idx][None],sensors[idx][None])[0]
            test=maps3(np.stack([probes[-1]]*2)[None],np.stack([sensors[-1],alternate])[None])[0]
            for l in range(2):
                for j in range(3):
                    hit=int(ex['win'][t-1024,j,l])
                    yh=calc(hit,r['rw'][b,0])
                    np.testing.assert_allclose(yh.max(),ex['pred'][t-1024,j,l],atol=1e-9)
                    win.append(hit);keep.append(keep[0]);values.append(yh);choices.append(int(ex['choice'][t-1024,j,l]))
                    sim=np.zeros(n);sim[idx]=(enc[j]*test[j,l]).sum((-1,-2));sims.append(sim.tolist())
        np.testing.assert_array_equal(np.argmax(values,axis=1),choices)
        samples.append(dict(label=label,t=int(t),truth=int(true+1),useful=bool(signal[t]),kept=keep,win=[int(v+1) for v in win],sim=sims,
                 choice=choices,pred=np.array(values).tolist(),actual=reward[t].tolist(),cmd=cmd[t].tolist(),content=a['x'][t].tolist(),forecast=r['forecast'][t].tolist(),
                 probe=probes[-1].tolist(),sensor=sensors[-1].tolist(),alternative=alternate.tolist(),broken=broken.tolist(),oldprobe=probes[true].tolist(),oldsensor=sensors[true].tolist()))
    return samples
def payload():
    data={}
    for n in SIZES:
        for d,name in enumerate(DOM):data[name+str(n)]=[examples(s,n,d) for s in SEEDS]
    return dict(cases=data,models=NAMES+[f'{m} · {g}' for g in ('matched','rotated') for m in ('Round','Gram','Project')])
if __name__=='__main__':render(BASE,fig(),payload(),alt=fig(True),**tables())
