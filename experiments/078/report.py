from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
X=json.loads((BASE/'diagnosis.json').read_text())
labels=[f'{key[:-len(str(k))]} · {k}' for key,(k,d) in cases.items()]
ink='#122e38';red='#b84425';teal='#006e6a';blue='#536f94'
def tx(x,y,t,size=15,al='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{al}" font-size="{size}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"/>'
def plot(first=True):
    title='First choice on a new object' if first else 'What did each pathway add?'
    names=['vs Recent','vs cue alone'] if first else ['Slow · first','Visit · first','Visit · later']
    colors=[teal,blue] if first else [teal,red,blue]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="348" viewBox="0 0 540 348" role="img"><title>{title}</title><rect width="540" height="348" rx="10" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+tx(19,31,title,21)
    x=lambda v:214+1050*v
    for j,label in enumerate(names):
        xx=22+j*168
        s+=ln(f'M{xx} 54h21',colors[j],7)+tx(xx+28,59,label)
    for p in [-.08,0,.08,.16,.24]:
        s+=ln(f'M{x(p)} 76V287',ink if not p else '#c2d5d1')+tx(x(p),306,p,14,'middle')
    for i,(key,name) in enumerate(zip(cases,labels)):
        yy=99+54*i
        s+=tx(107,yy+5,name,15,'end')
        for j,c in enumerate(colors):
            v,lo,hi=(Z[key]['First']['Shared'][['DirectRecent','DirectLocal'][j]] if first else X[key][['First','First','Updated'][j]]['stats'][0][int(j==0)])[:3]
            y=yy+15*(j-(len(colors)-1)/2)
            s+=ln(f'M{x(0)} {y}H{x(v)}',c,10)+ln(f'M{x(lo)} {y-4}v8m0 -4H{x(hi)}m0 -4v8',ink,1.4)
    return s+tx(270,333,'Mean regret saved per choice',16,'middle')+'</g></svg>'
def fmt(x):
    return f'{x[0]:.4f} [{x[1]:.4f}, {x[2]:.4f}]'
def block(title,rows,fn):
    return table([title,*labels],[[r,*[fn(k,j) for k in cases]] for j,r in enumerate(rows)])
def comp(title,rows):
    return block(title,[r[0] for r in rows],lambda k,j:fmt(Z[k][rows[j][1]][rows[j][2]][rows[j][3]]))
def tables():
    primary=comp('First · savings',[('Given vs Recent','First','Shared','GivenRecent')]+[(m+' vs '+name,'First',kind,m+n)
         for m in NAMES[:2] for name,kind,n in [('Recent','Shared','Recent'),('Delay','Shared',m[0]+'Delay'),('Recent · Private','Private','Recent'),('Recent · difference','Difference','Recent')]])
    agg=comp('General use',[(m+' vs '+name,w,kind,m+n) for m in NAMES[:2] for name,kind,w,n in [
        ('Recent · life','Shared','Life','Recent'),('Only · updated','Shared','Updated',m[0]+'Only'),
        ('Local · private updated','Private','Updated','Local'),('Recent · private life','Private','Life','Recent')]]+
        [('Centers vs '+n+' · '+w,w,'Shared','Centers'+n) for n in ['Direct','Fixed'] for w in ['First','Life']])
    continuity=comp('Switches',[(m+' vs Recent · '+w,w,'Shared',m+'Recent') for m in NAMES[:2] for w in ['EarlyChange','EarlyReturn']]+
        [('Recent vs '+m+' · '+w,w,'Shared','Recent'+m) for m in NAMES[-2:] for w in ['Change','Return']])
    aperture=comp('Direct vs baseline',[(w+' · '+m,w,'Shared','Direct'+m) for w in ['First','Short','Long','New','AllFirst'] for m in ['Recent','Local']])
    items=[(w,v,i) for v in [0,1] for w in ('First','Short','Long','Updated') for i in [0,1]]
    mute=block('Direct · one choice',[f"{['Shared','Private'][v]} · {w} · {['visit','slow'][i]}" for w,v,i in items],
        lambda k,j:fmt(X[k][items[j][0]]['stats'][items[j][1]][items[j][2]]))
    counts=block('Window',Z['Motion8'].keys(),lambda k,j:f"{list(Z[k].values())[j]['means']['count']:.1f}")
    detail=''
    for w in Z['Motion8']:
        detail+='<details><summary>'+w+'</summary>'
        detail+=block('Shared work',['Work loss','Energy','Retrieval rate'],lambda k,j:f"{Z[k][w]['means'][['work','energy','hit'][j]]:.3f}")
        for v,kind in enumerate(('Shared','Private')):
            def row(k,i):
                a=Z[k][w]['means']
                return ' / '.join(f'{a[x][v][i]:.3f}' for x in ('regret','reward','mse'))+(' / '+f"{a['gain'][v][i]:.3f}" if i<6 else '')
            detail+=block(kind,NAMES[:len(Z['Motion8'][w]['means']['regret'][v])],row)
        detail+='</details>'
    return dict(primary=primary,agg=agg,cont=continuity,aperture=aperture,mute=mute,counts=counts,detail=detail)
if __name__=='__main__':
    payload=dict(cases=json.loads((BASE/'examples.json').read_text()),labels=labels,models=NAMES)
    render(BASE,plot(),payload,alt=plot(False),**tables())
