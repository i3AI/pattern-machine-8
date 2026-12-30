from score import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
labels={c+str(d):f'{c} · {d}' for d in WIDTHS for c in CASES}
ink,teal,red,blue='#122e38','#006e6a','#b84425','#536f94'
colors={'Predict':teal,'Change':red,'Sweep':blue}
def svg(w,h,label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{label}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" stroke-width="{width}" fill="none"/>'
def plot(key,title):
    s=svg(540,338,title)+txt(15,29,title,20)
    for j,(m,c) in enumerate(colors.items()):
        s+=line(f'M{16+j*139} 55h21',c,8)+txt(45+j*139,60,m,16)
    x=lambda v:145+360*v
    for i in range(5):
        u=x(i*.25)
        s+=line(f'M{u} 74V304','#c2d3cf')+txt(u,325,f'{25*i}%',14,'middle')
    for i,(name,label) in enumerate(labels.items()):
        v=z[name][key];y=98+57*i
        s+=txt(12,y+7,label,15)
        for j,(m,c) in enumerate(colors.items()):
            a,l,h=v['stats'][m][:3];p=y+13*(j-1)
            s+=line(f'M145 {p}H{x(a)}',c,9)
            s+=line(f'M{x(l)} {p}H{x(h)}M{x(l)} {p-3}v6M{x(h)} {p-3}v6',ink,1.6)
    return s+'</g></svg>'
def scores():
    rows=[]
    for key,label in labels.items():
        for p in ['HiddenCost','Paired']:
            q=z[key][p];a,l,h,w=q['diff']['Change-Predict'][:4]
            rows.append([label,'All hidden' if p=='HiddenCost' else 'Shock pair',
                         *[f'{q["mean"][m]:.4f}' for m in colors],f'{a:.4f} [{l:.4f}, {h:.4f}]',f'{w}/16'])
    return table(['Process · actions','Window',*colors,'Change − Predict [95%]','Wins'],rows)
def allscores():
    return ''.join('<h3>'+label+'</h3>'+table(['Policy','Panel MSE','Goal cost','Sensor','World','Mirror','Return','Contrast saved'],
        [[m,*[f'{z[key][p]["mean"][m]:.4f}' for p in ['HiddenError','HiddenCost','Sensor','World','Mirror','ReturnCost']],
          f'{max(0,z[key]["Contrast"]["mean"][m]):.1%}'] for m in NAMES]) for key,label in labels.items())
def collect():
    results={}
    for i in range(4):
        d,c=jobs(i); runs=results[c+str(d)]=[]
        for seed in SEEDS:
            a=load(seed,d,c)
            t=a['fork']
            z0=a['target']
            hit=np.any(a['pick'][t,0,None]==a['pair'][t],axis=1)
            err=((a['branches'][:,:,0]-z0)**2).mean((1,2))
            diff=np.linalg.norm(z0[:,0]-z0[:,1],axis=1)
            assert hit.any() and (~hit).any()
            # Matched examples selected after scoring. Save both possible responses at the chosen address.
            ids=[0,1,len(t)-1,np.argmax(diff*hit),np.argmax(diff*~hit),np.argmax(err)]
            world0=world(seed,d,c)
            values=[]
            for j in ids:
                h=t[j]; ix=a['times'].searchsorted(h)
                factual=world0['change'][h];other=world0['forks'][h][1]
                delta=np.stack([factual,other] if a['sensor'][h] else [other,factual])
                np.testing.assert_allclose(delta[:,a['pick'][h,0]].shape,(2,2*d))
                values.append(dict(t=int(h),sensor=bool(a['sensor'][h]),pair=a['pair'][h].tolist(),
                     sign=int(world0['sign'][h]),x=a['x'][ix].tolist(),p=a['branches'][j].tolist(),
                     y=z0[j].tolist(),goal=a['goal'][h].tolist(),cmd=a['act'][j].tolist(),
                     pick=a['pick'][h].tolist()+[-1,-1],prior=a['prior'][ix].tolist(),pre=a['pre'][ix].tolist(),
                     delta=delta[:,a['pick'][h,:5]].tolist()))
            runs.append(values)
    return dict(methods=NAMES,streams=results)
if __name__=='__main__':
    render(BASE,plot('Contrast','How much of the difference was recovered?'),collect(),
        hits=plot('Hit','Did the pulse reach an affected coordinate?'),score=scores(),more=allscores())
