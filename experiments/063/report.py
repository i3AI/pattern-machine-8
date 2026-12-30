from score import *
from reports.notebook import render,table
data=json.loads((BASE/'summary.json').read_text())
ink,green,orange,gray='#122e38','#006e6a','#b84425','#58708a'
colors={'Relay':green,'Carry':orange,'Now':gray}
directions={'PitchCopy':'Motion → Pitch','MotionCopy':'Pitch → Motion','PitchLearn':'Pitch','MotionLearn':'Motion'}
copies=['PitchCopy','MotionCopy']
def svg(w,h,label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{label}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(d,color,width=1):
    return f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none"/>'
def thumb():
    s=svg(540,318,'Mean squared error across transfer')+txt(17,30,'Error on the stream without answers',21)
    for i,key in enumerate(copies):
        y=58+128*i
        s+=txt(18,y,directions[key],16)
        for j,(m,c) in enumerate(colors.items()):
            v=data[key]['Life']['mean'][m]
            u=y+j*30+11
            s+=txt(18,u+13,m)+f'<rect x="98" y="{u}" width="{v*769}" height="17" fill="{c}"/>'+txt(516,u+14,f'{v:.4f}',15,'end')
    for j in range(5):
        x=98+j*76.9
        s+=line(f'M{x} 285v6',ink)+txt(x,308,f'{j/10:.1f}',14,'middle')
    return s+'</g></svg>'
def curve(key):
    s=svg(540,318,directions[key])+txt(16,30,directions[key],21)
    x=lambda i:54+449*i/48
    y=lambda v:58-102*np.log10(v)
    s+=f'<rect x="{x(16)}" y="41" width="{x(32)-x(16)}" height="230" fill="#f8dfc8"/>'
    for j in [1,.3,.1,.03,.01]:
        s+=line(f'M54 {y(j)}H503','#baccc6')+txt(46,y(j)+5,j,14,'end')
    for i in [0,16,32,48]:
        s+=txt(x(i),296,f'{256*i:,}',14,'middle')
    for m,c in colors.items():
        d='M'+' L'.join(f'{x(i+.5):.2f} {y(v):.2f}' for i,v in enumerate(data[key]['curve'][m]))
        s+=line(d,c,2.8)
    return s+'</g></svg>'
def summary():
    rows=[]
    for k in directions:
        for p in ['Life','Sparse']:
            rec=data[k][p]
            a,b,c,w=rec['diff']['Carry-Relay'][:4]
            rows.append([directions[k],p,*[f'{rec["mean"][m]:.4f}' for m in ['Carry','Relay']],f'{a:.4f} [{b:.4f}, {c:.4f}]',f'{w}/16'])
    return table(['Stream','Period','Carry','Relay','Carry − Relay [95%]','Relay wins'],rows)
def controls():
    val=lambda k,m:f'{data[k]["Life"]["mean"][m]:.4f}' if m in data[k]['Life']['mean'] else '—'
    return table(['Method',*[directions[k] for k in directions]],[[m,*[val(k,m) for k in directions]] for m in NAMES])
def reading():
    return table(['Transfer','Policy','Fast write','Fast hold','Slow write','Slow hold'],
        [[directions[k],m,*[f'{data[k]["Sparse"+level][m][j]:.4f}' for level in ['last','zs'] for j in ['on','off']]] for k in copies for m in METHODS])
def collect():
    result={key:[] for key in KEYS}
    for seed in SEEDS:
        a=load(seed)
        for k,b,key in situations():
            r=generate(seed,k)
            n=k+1
            records=[]
            p=a['pred'][k,b,:,:,:n]
            y=a['y'][k,:,:n]
            err=((p[:,1]-y)**2).mean(-1)
            for t in (255,4095,4096,4340,7168,8191,8192,12287,S+err[S:].argmax(),a['age'][k].argmax()):
                t=int(t)
                j=slice(max(t-15,0),t+1)
                end=r['end'][t]+1
                ix=slice(end-r['count'][t],end)
                records.append(dict(t=t,x=r['xf'][ix,1:].tolist(),v=r['v'][ix,:n].tolist(),
                    flag=r['zf'][ix].tolist(),s=r['xs'][t,1:].tolist(),slow=bool(r['zs'][t]),age=int(a['age'][k,t]),
                    g=a['gate'][k,b,t].tolist(),p=p[j].tolist(),y=y[j].tolist()))
            result[key].append(records)
    return dict(streams=result,methods=NAMES)
if __name__=='__main__':
    render(BASE,thumb(),collect(),summary=summary(),controls=controls(),reading=reading(),pitch=curve(copies[0]),motion=curve(copies[1]))
