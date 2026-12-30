from contrast import *
from reports.notebook import render,table
z=json.loads((BASE/'summary.json').read_text())
cases={c+str(d):f'{c} first · {d}' for d,c in JOBS}
ink,teal,red,blue='#122e38','#006e6a','#b84425','#536f94'
def svg(title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 346" width="540" height="346" role="img"><title>{title}</title><rect width="540" height="346" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+txt(18,31,title,20)
def txt(x,y,t,size=15,anchor='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,col,width=1):
    return f'<path d="{path}" stroke="{col}" stroke-width="{width}" fill="none"/>'
other=json.loads((BASE/'extra.json').read_text())
def plot(controls=False):
    names=['Blend','Half','Shift'] if controls else ['Blend','Current','Return']
    title='Removing or shifting the forecast' if controls else 'Control cost when half the sensors go dark'
    s=svg(title)
    for j,(m,col) in enumerate(zip(names,[teal,red,blue])):
        a=18+155*j
        s+=line(f'M{a} 57h22',col,6)+txt(a+29,62,m,16)
    x=lambda v:144+370*v/.65
    for j in range(4):
        u=x(j/5)
        s+=line(f'M{u} 80V309','#bfcec9')+txt(u,331,f'{j/5:g}',15,'middle')
    for i,(k,label) in enumerate(cases.items()):
        y=104+59*i
        s+=txt(12,y+5,label,15)
        for j,(m,col) in enumerate(zip(names,[teal,red,blue])):
            v,l,h=(other if m in EXTRA else z)[k]['ControlGapCost']['stats'][m][:3]
            b=y+(j-1)*14
            s+=line(f'M144 {b}H{x(v)}',col,10)+line(f'M{x(l)} {b}H{x(h)}M{x(l)} {b-3}v6M{x(h)} {b-3}v6',ink,1.5)
    return s+'</g></svg>'
def main_table():
    rows=[]
    for k,label in cases.items():
        for key,period in [('ControlGapCost','Gaps'),('ControlCost','All')]:
            q=z[k][key]
            a,l,h,w=q['diff']['Current-Blend'][:4]
            rows.append([label,period,*[f'{q["stats"][m][0]:.4f}' for m in ['Blend','Current','Sensor','Return']],
                         f'{a:.4f} [{l:.4f}, {h:.4f}]',f'{w}/16'])
    return table(['First law · motors','Ticks','Blend','Current','Sensor','Return','Current − Blend [95%]','Wins'],rows)
def results():
    keys=['ControlCost','ControlClearCost','ControlGapCost','ControlGapOwn','BeforeGapCost','RotatedGapCost','SwitchedGapCost','ReturnedGapCost','LateCost','LateCommon']
    def stat(k,v,m):
        q=(other if m in EXTRA else z)[k].get(v)
        return f'{q["stats"][m][0]:.4f}' if q else '—'
    return ''.join('<h3>'+label+'</h3>'+table(['Method','All','Clear','Gap','Gap MSE','Start','Rotated','Switch','Restore','Late','Common'],
        [[m,*[stat(k,v,m) for v in keys]] for m in MODELS+EXTRA]) for k,label in cases.items())
def collect():
    streams={}
    for d,c in JOBS:
        records=streams[c+str(d)]=[]
        for s in SEEDS:
            a=draw(s,d);r=load(s,d,c);e=get(s,d,c);t=r['ticks']
            for k in e:r[k]=np.concatenate([r[k],e[k]],axis=int(k!='reader'))
            mat=a['maps'][((t>=L)&(t<H)).astype(int)]
            test=rows(a['test'][t],mat)+a['nt'][t]
            target=a['test'][t]@a['p']
            w=r['reader']
            common=rows(project(test[:,None],r['effect']),w[None,:,1:])+w[None,:,0]
            np.testing.assert_allclose(((common-target[:,None])**2).mean(-1),r['loss'][t,:,2])
            record={k:r[k].tolist() for k in ['ticks','x','y','pred','code','prior','local']}
            record.update(cmd=r['cmd'][t].tolist(),cost=r['loss'][t,:,0].tolist(),mask=r['mask'][t].tolist(),
                          test=test.tolist(),target=target.tolist(),common=common.tolist())
            records.append(record)
    return dict(models=MODELS+EXTRA,cases=streams)
if __name__=='__main__':
    render(BASE,plot(),collect(),alt=plot(True),main=main_table(),details=results())
