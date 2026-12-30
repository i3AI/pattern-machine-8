from score import *
from reports.notebook import render,table,bars
Z=json.loads((BASE/'summary.json').read_text())
def ci(u,d=4):return f"{u['mean']:+.{d}f} [{u['lo']:+.{d}f}, {u['hi']:+.{d}f}]"
def records(i):
    s=load(i)
    data={k:s[k].tolist() for k in ('x','p','y','t')}
    # Store exact release locations at entry and late in each controlled visit.
    data['raster']=[]
    for b in (0,765,1597,2429):
        area=np.unpackbits(s['fire'][:,b*8:b*8+24],axis=1)
        data['raster'].append([[np.flatnonzero(site).tolist() for site in f.T] for f in area])
    return data
def main():
    rows=[];acc=[];returns=[];events=[];scale=[];colors=['#006e6a','#b84425']
    plots=[]
    for n in [16,48,80]:
        r=Z[str(n)];w=r['windows'];late=w['Far late']
        for m,name in enumerate(NAMES):
            rows.append([n,name,f"{late['loss']['mean'][m]:.4f}",f"{late['sign']['mean'][m]:.2%}",ci(late['loss']['diff'][m]) if m else '—'])
            if m not in (4,6):
                acc.append([n,name,*[f"{late[k]['mean'][m]:.2%}" for k in ['x','y','cue','joint','short']],ci(late['x']['diff'][m]) if m else '—'])
        for label in ('First late','Long late','Return entry','Return early','Return late','Far all','Short late','All late','Text','Ink','Life'):
            v=w[label]['loss']
            returns.append([n,label,f"{v['mean'][0]:.4f}",*[ci(v['diff'][m]) for m in [1,5,6]]])
        for m in [0,1,2,3,5]:
            e=r['events'][m]
            events.append([n,NAMES[m],f'{e[0]:.1f}',f'{e[1]:.2%}',f'{e[2]:.2%}',f'{e[3]:.2f}',f'{e[4]:.1f}'])
        scale.append([n,f"{r['fraction']:.1%}" if r['fraction'] is not None else '—',ci(r['growth'][1]),ci(r['growth'][5])])
    for key,title in [('x','Teaching paths reaching the far source'),('loss','Far forecast error · lower is better')]:
        v=[(f'{n} · {NAMES[m]}',Z[str(n)]['windows']['Far late'][key]['mean'][m],colors[m]) for n in (16,48,80) for m in (0,1)]
        plots.append(bars(title,v,maximum=1 if key=='x' else 1.1,percent=key=='x'))
    render(BASE,plots[0],dict(z=Z,locks=json.loads((BASE/'arrest.json').read_text()),s=[records(i) for i in range(36)],names=NAMES),other=plots[1],
        acc=table(['Sites','Rule','Far source','Other','Cue','All three','Short','Pulse − rule · far [95%]'],acc),
        score=table(['Sites','Rule','MSE','Sign error','Rule − Pulse [95%]'],rows),
        events=table(['Sites','Rule','Releases per site','Followed packet','Full','Mean length','Unfinished'],events),
        scale=table(['Sites','Global gain retained','Δ vs Permute','Δ vs Global'],scale),
        returns=table(['Sites','Window','Pulse','vs Permute','vs Global','vs Private'],returns))
if __name__=='__main__':main()
