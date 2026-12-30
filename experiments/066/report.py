from score import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
cases={c+str(d):f'{c} · {d}' for d,c in JOBS}
ink,teal,red,blue='#122e38','#006e6a','#b84425','#536f94'
def svg(title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 346" width="540" height="346" role="img"><title>{title}</title><rect width="540" height="346" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+txt(18,31,title,20)
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,col,width=1):
    return f'<path d="{path}" stroke="{col}" stroke-width="{width}" fill="none"/>'
def legend(s):
    for j,(m,col) in enumerate(zip(['Difference','Direct','Joint'],[teal,red,blue])):
        a=18+155*j
        s+=line(f'M{a} 57h22',col,6)+txt(a+29,62,m,16)
    return s
def bars():
    s=legend(svg('Cost while the sensor was rotated'))
    x=lambda v:112+400*v/2
    for j in range(5):
        u=x(j/2)
        s+=line(f'M{u} 80V309','#bfcec9')+txt(u,331,f'{j/2:g}',15,'middle')
    for i,(k,label) in enumerate(cases.items()):
        y=104+59*i
        s+=txt(12,y+5,label,15)
        for j,(m,col) in enumerate(zip(['Difference','Direct','Joint'],[teal,red,blue])):
            v,l,h=z[k]['ChangedCost']['stats'][m][:3]
            b=y+(j-1)*14
            s+=line(f'M112 {b}H{x(v)}',col,10)+line(f'M{x(l)} {b}H{x(h)}M{x(l)} {b-3}v6M{x(h)} {b-3}v6',ink,1.5)
    return s+'</g></svg>'
def trace():
    s=legend(svg('Ring · 16 motors across time'))
    x=lambda t:44+472*(t-G)/(N-G)
    y=lambda v:292-198*np.log2(v/.125)/6
    s+=f'<rect x="{x(L)}" y="89" width="{x(H)-x(L)}" height="203" fill="#f5e4d4"/>'
    for a in (.125,.25,.5,1,2,4,8):
        s+=line(f'M44 {y(a)}H516','#c8d3ce')+txt(39,y(a)+5,f'{a:g}',12,'end')
    for a in [G,L,H,N]:s+=txt(x(a),313,a,13,'middle')
    s+=txt(278,335,'Tick',14,'middle')+txt((x(H)+x(L))/2,85,'Sensor rotated',13,'middle')
    for i,col in zip([0,2,1],[blue,red,teal]):
        v=z['Ring16']['curve'][0][i]
        assert max(v[16:])<8 and min(v[16:])>.125
        s+=line('M'+' L'.join(f'{x(t*64+32):.2f} {y(v[t]):.2f}' for t in range(16,72)),col,2.7)
    return s+'</g></svg>'
def main_table():
    rows=[]
    for k,label in cases.items():
        r=z[k]['ChangedCost']
        v,l,h,w=r['diff']['Direct-Difference'][:4]
        rows.append([label,*[f'{r["stats"][m][0]:.3f}' for m in ['Difference','Direct','Joint','Idle']],
                     f'{v:+.3f} [{l:+.3f}, {h:+.3f}]',f'{w}/16'])
    return table(['Process · motors','Difference','Direct','Joint','Idle','Direct − Difference [95%]','Difference wins'],rows)
def results():
    keys=['BeforeCost','ImmediateCost','ChangedCost','SettledCost','ReturnCost','LateCost','ChangedMatched','LateMatched','ChangedOwn','ChangedMap']
    return ''.join('<h3>'+label+'</h3>'+table(['Method','Before','First 128','Changed','Settled','Return','Late','Common','Late common','Own','Map'],
        [[m,*[f'{z[k][v]["stats"][m][0]:.4f}' for v in keys]] for m in MODELS]) for k,label in cases.items())
def collect():
    cases={}
    for d,c in JOBS:
        rows=cases[c+str(d)]=[]
        for s in SEEDS:
            r=load(s,d,c);a=draw(s,d)
            vals={k:r[k].tolist() for k in ['test','target','common','x','y','pred']}
            vals.update(cmd=r['cmd'][TICKS].tolist(),goal=a['goal'][TICKS].tolist(),cost=r['loss'][TICKS,:,0].tolist())
            rows.append(vals)
    return dict(models=MODELS,ticks=TICKS.tolist(),cases=cases)
if __name__=='__main__':
    render(BASE,bars(),collect(),trace=trace(),main=main_table(),details=results())
