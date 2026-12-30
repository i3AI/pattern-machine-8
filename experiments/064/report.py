from separate import *
from reports.notebook import render,table
data,diag=[json.loads((BASE/file).read_text()) for file in ['summary.json','extra.json']]
labels={c+str(n):f'{c} first · {n}' for n in WIDTHS for c in DOM}
ink,green,rust,blue='#122e38','#006e6a','#b84425','#566d97'
colors={'Stack':rust,'Chain':blue,'Repeat':green}
def svg(w,h,label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{label}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(d,color,width=1):
    return f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none"/>'
def dot(x,y,c,r=6):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
def thumb():
    s=svg(550,308,'Mean squared error on all ticks')+txt(16,30,'Lifetime error',22)
    for j,(m,c) in enumerate(colors.items()):
        s+=dot(204+108*j,24,c)+txt(216+108*j,30,m)
    x=lambda v:151+188*np.log10(10*v)
    for u in [.1,.2,.5,1,2,5,10]:
        s+=line(f'M{x(u)} 55V264','#bdcdc8')+txt(x(u),286,u,14,'middle')
    for j,(key,label) in enumerate(labels.items()):
        y=86+49*j
        s+=txt(12,y+5,label)+line(f'M151 {y}H527','#bdcdc8')
        for m,c in colors.items():
            s+=dot(x(data[key]['Life']['mean'][m]),y,c)
    return s+'</g></svg>'
def curves():
    s=svg(550,308,'Motion first, 32 channels')+txt(17,30,'Motion first · 32 channels',21)
    x=lambda i:54+457*i/48
    y=lambda v:113-108*np.log10(v)
    s+=f'<rect x="{x(16)}" y="42" width="{x(32)-x(16)}" height="224" fill="#f7dfc8"/>'
    for j in [4,2,1,.3,.1,.05]:
        s+=line(f'M54 {y(j)}H511','#baccc6')+txt(46,y(j)+5,j,14,'end')
    for i in [0,16,32,48]:
        s+=txt(x(i),289,f'{512*i:,}',14,'middle')
    for m,c in colors.items():
        d='M'+' L'.join(f'{x(j+.5):.2f} {y(v):.2f}' for j,v in enumerate(data['Motion32']['curve'][NAMES.index(m)]))
        s+=line(d,c,2.8)
    return s+'</g></svg>'
def scoretable():
    rows=[]
    for key,label in labels.items():
        rec=data[key]['Life']
        a,l,h=rec['diff']['Repeat-Stack'][:3]
        c=rec['diff']['Chain-Stack']
        rows.append([label,*[f'{rec["mean"][m]:.3f}' for m in colors],f'{-a:.3f} [{-h:.3f}, { -l:.3f}]',f'{c[3]}/16'])
    return table(['Start · width',*colors,'Stack − Repeat [95%]','Stack beats Chain'],rows)
def ablate():
    rows=[]
    for key,label in labels.items():
        rec=diag[key]['Life']
        a,l,h,w=rec['diff']['Repeat-Values'][:4]
        rows.append([label,*[f'{m:.4f}' for m in rec['mean'][:3]],f'{a:.3f} [{l:.3f}, {h:.3f}]',f'{w}/16'])
    return table(['Start · width',*EXTRA,'Repeat − Values [95%]','Values wins'],rows)
def windows():
    rows=[]
    for key,label in labels.items():
        for m in ['Stack','Chain','Repeat','Known']:
            rows.append([label,m,*[f'{data[key][p]["mean"][m]:.4f}' for p in ['Initial','Middle','Return','Delayed','Hold']]])
    return table(['Start · width','Method','Late first','Late middle','Late return','Delayed','Hold'],rows)
def collect():
    result={key:[] for key in labels}
    for n in WIDTHS:
        for k,c in enumerate(DOM):
            for seed in SEEDS:
                row=load(seed,k,n)
                a=world(seed,k,n)
                with np.load(dest(seed,k,n)) as z:
                    p=np.concatenate([row['pred'],z['pred']],1).astype(float)
                    gates=z['g']
                err=np.mean((p-row['y'][:,None])**2,2)
                times=[1023,S-1,S,2*S-1,2*S,D-1,int(np.argmax(err[:,0])),int(np.argmax(err[:,13])),
                       int(np.flatnonzero(row['s']&~row['f']&(np.arange(D)>=2*S))[0])]
                saved=[]
                for t in times:
                    j=slice(max(t-15,0),t+1)
                    saved.append(dict(t=t,x=a['x'][t,1:].tolist(),p=p[j].tolist(),y=row['y'][j].tolist(),
                        event=[bool(row['f'][t]),bool(row['s'][t])],memory=row['memory'][t].tolist(),
                        g=row['g'][t].tolist(),vg=gates[t].tolist()))
                result[c+str(n)].append(saved)
    return dict(streams=result,methods=NAMES+EXTRA)
if __name__=='__main__':
    allmodels=table(['Method',*labels.values()],[[m,*[f'{data[key]["Life"]["mean"][m]:.4f}' for key in labels]] for m in NAMES])
    render(BASE,thumb(),collect(),curve=curves(),score=scoretable(),diag=ablate(),more=allmodels,windows=windows())
