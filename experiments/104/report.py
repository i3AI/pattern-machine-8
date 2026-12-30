from score import *
from reports.notebook import render,table,bars
Z=json.loads((BASE/'summary.json').read_text())
def ci(u,d=4):return f"{u['mean']:+.{d}f} [{u['lo']:+.{d}f}, {u['hi']:+.{d}f}]"
def records(i):
    s=load(i)
    data={k:s[k].tolist() for k in ('x','p','y','t')}
    q=s['diag'].reshape(5,3,32,cfg(i)[1],3).sum((2,3))
    data['diag']=(q[1:]/q[0]).tolist()
    return data
def main():
    rows=[];proj=[];returns=[];costs=[];scale=[]
    for n in [16,48,80]:
        r=Z[str(n)];w=r['windows'];late=w['Far late']
        for m,name in enumerate(NAMES):
            rows.append([n,name,f"{late['loss']['mean'][m]:.4f}",f"{late['sign']['mean'][m]:.2%}",ci(late['loss']['diff'][m]) if m else '—',ci(r['lateSavings'][m]) if m!=5 else '—'])
            if m<4:
                proj.append([n,name,*[ci(a) for a in r['projection'][m][3]]])
            if m<5:
                e=r['costs'][m]
                costs.append([n,name,f"{e[4]:,.0f}",f"{e[0]:,.0f}",f"{e[7]:.2%}",f"{e[2]:.3%}",ci(r['relative'][m])])
        for label in ('First late','Long late','Return entry','Return early','Return late','Far all','Short late','All late','Text','Ink','Life'):
            v=w[label]['loss']
            returns.append([n,label,f"{v['mean'][0]:.4f}",*[ci(v['diff'][m]) for m in [5,6,8,9]]])
        scale.append([n,ci(r['growth'][6]),ci(r['growth'][5])])
    plot=bars('Span · squared update discrepancy',[(f'{n} · '+('Local' if j==1 else 'Previous'),Z[str(n)]['projection'][0][3][j]['mean'],('#006e6a' if j==1 else '#b84425')) for n in [16,48,80] for j in [1,2]],maximum=.5,percent=True)
    other=bars('Distant error · lower is better',[(f'{n} · '+NAMES[j],Z[str(n)]['windows']['Far late']['loss']['mean'][j],('#006e6a' if j==0 else '#b84425')) for n in [16,48,80] for j in [0,5]],maximum=1)
    render(BASE,plot,dict(z=Z,s=[records(i) for i in range(36)],names=NAMES),other=other,
        proj=table(['Sites','Features','Request','Local update','Previous site'],proj),
        score=table(['Sites','Rule','MSE','Sign error','Rule − Span [95%]','Rule − Late [95%]'],rows),
        costs=table(['Sites','Rule','Packets','Late pairs','Missing','Capped','Error / zero [95%]'],costs),
        scale=table(['Sites','Δ vs Pulse','Δ vs Late'],scale),
        returns=table(['Sites','Window','Span','vs Late','vs Pulse','vs Global','vs Private'],returns))
if __name__=='__main__':main()
