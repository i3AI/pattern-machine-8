from diagnose import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
X=json.loads((BASE/'diagnosis.json').read_text())
labels=[f'{DOM[d]} · {n}' for n,d in cases.values()]
ink='#122e38';red='#b84425';teal='#006e6a';blue='#536f94'
def tx(x,y,t,size=15,al='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{al}" font-size="{size}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"/>'
def plot(recovery=False):
    title='What happened when the first world returned?' if recovery else 'Which reader made the better reservation?'
    names=['Loop','Isolated','Old'] if recovery else ['vs Flat','vs Lean','vs Add']
    colors=[teal,blue,red]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="350" viewBox="0 0 540 350" role="img"><title>{title}</title><rect width="540" height="350" rx="10" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+tx(16,30,title,19)
    x=lambda v:133+5.6*v if recovery else 340+618*v
    for j,label in enumerate(names):
        xx=26+j*160
        s+=ln(f'M{xx} 53h21',colors[j],7)+tx(xx+28,58,label)
    for p in ([0,15,30,45,60] if recovery else [-.3,-.2,-.1,0,.1,.2]):
        s+=ln(f'M{x(p)} 76V287',ink if not p else '#c2d5d1')+tx(x(p),306,p,14,'middle')
    for i,(key,name) in enumerate(zip(cases,labels)):
        yy=99+54*i
        s+=tx(112,yy+5,name,15,'end')
        for j,c in enumerate(colors):
            if recovery:
                v=1000*Z[key]['EarlyReturn']['means']['regret'][1][[0,11,10][j]]
            else:
                v,lo,hi=np.array(Z[key]['Life']['Next'][['LoopFlat','LoopLean','LoopAdd'][j]][:3])*1000
            y=yy+15*(j-1)
            s+=ln(f'M{x(0)} {y}H{x(v)}',c,10)
            if not recovery:s+=ln(f'M{x(lo)} {y-4}v8m0 -4H{x(hi)}m0 -4v8',ink,1.4)
    return s+tx(270,335,'Next regret per 1,000 choices · first 128 ticks' if recovery else 'Next regret saved by Loop per 1,000 choices',15,'middle')+'</g></svg>'
def fmt(a):
    return f'{a[0]:.6f} [{a[1]:.6f}, {a[2]:.6f}]'
def block(title,rows,fn):
    return table([title,*labels],[[r,*[fn(k,j) for k in cases]] for j,r in enumerate(rows)])
def pairs(title,rows):
    return block(title,[r[0] for r in rows],lambda k,j:fmt(Z[k][rows[j][1]][rows[j][2]][rows[j][3]]))
def tables():
    primary=pairs('Loop vs comparison',[(m+' · '+h,'Life',h,'Loop'+m) for m in ['Fresh','Wrong','Persist','Flat','Lean','Add'] for h in ['Now','Next']]+[('Given vs Fresh · Next','Life','Next','GivenFresh')])
    cond=pairs('Current savings',[(w+' · '+c,w+c,'Now','Loop'+m) for w in ['Start','Away','Return'] for c,m in [('Conflict','Fresh'),('Surprise','Context')]])
    keep=pairs('Savings',[(w+' · Loop vs Isolated',w,'Next','LoopIsolated') for w in ['EarlyReturn','Return','LateReturn']]+[('Return · Old vs Fresh · '+h,'Return',h,'OldFresh') for h in ['Now','Next']])
    add=block('Additional contrast',['Add vs Lean · Next'],lambda k,j:fmt(X[k]['AddLean']))
    names=list(Z['Springs12'])
    def count(k,j):
        w=names[j];t=Z[k][w]['means']['count'];parent=w.replace('Conflict','').replace('Surprise','')
        return f'{t:,.1f}'+(f" ({t/Z[k][parent]['means']['count']:.1%})" if parent!=w else '')
    counts=block('Pair decisions',names,count)
    detail=''
    for w in names:
        detail+='<details><summary>'+w+'</summary>'
        def row(k,j):
            a=Z[k][w]['means']
            return ' / '.join(f"{a[f][h][j]:.6f}" for f in ['regret','mse'] for h in [0,1])
        detail+=block('Reader',Z['Springs12'][w]['names'],row)+'</details>'
    return dict(primary=primary,cond=cond,keep=keep,add=add,counts=counts,detail=detail)
if __name__=='__main__':
    data=dict(labels=labels,models=METHODS+['Isolated'],trace=SELECT,
              series=[x['means'] for x in X.values()],
              records=[[json.loads((BASE/'examples'/(path(s,n,d).stem+'.json')).read_text()) for s in SEEDS] for n,d in cases.values()])
    render(BASE,plot(),data,alt=plot(True),**tables())
