from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
X=json.loads((BASE/'withdraw.json').read_text())
cases={name+str(n):f'{name} · {n}' for n in SIZES for name in DOM}
teal,red,blue,ink='#006e6a','#b84425','#536f94','#122e38'
def tx(x,y,t,size=15,anc='start',col=ink):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anc}" fill="{col}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none"/>'
def fig(alt):
    title='What happens when the rule flips?' if alt else 'Which memories earned their place?'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 342" width="540" height="342" role="img"><title>{title}</title><rect width="540" height="342" fill="#edf3ef" rx="10"/><g font-family="Helvetica,Arial,sans-serif">'+tx(16,30,title,21)
    for j,(name,col) in enumerate([('Value',teal),('Count',red),('Random',blue)]):
        x=42+154*j
        s+=ln(f'M{x} 54h24',col,6)+tx(x+33,59,name)
    if not alt:
        x=lambda a:112+15.4*a
        for t in range(0,26,5):
            s+=ln(f'M{x(t)} 74V286','#c2d5d1')+tx(x(t),306,t,14,'middle')
        for i,(key,title) in enumerate(cases.items()):
            a=Z[key]['Ordered']['Life']['stats']; y=98+i*54
            s+=tx(102,y+6,title,15,'end')
            for j,(name,col) in enumerate([('Value',teal),('Count',red),('Random',blue)]):
                q=a[name]
                v=y+(j-1)*13
                s+=ln(f'M112 {v}H{x(q[0])}',col,10)
                s+=ln(f'M{x(q[1])} {v-4}v8m0 -4H{x(q[2])}m0 -4v8',ink,1.5)
        s+=tx(274,330,'Lifetime error saved against Zero (%)',16,'middle')
    else:
        x=lambda a:57+452*a/6144
        y=lambda a:206-a*3.65
        s+=f'<rect x="{x(2048)}" y="74" width="{x(4096)-x(2048)}" height="210" fill="#f3dcca"/>'
        for j in (-20,-10,0,10,20,30):
            s+=ln(f'M57 {y(j)}H509','#a6bcb9' if j else ink)+tx(46,y(j)+5,str(j)+'%',14,'end')
        for j,name in enumerate(['Initial','Reversed','Return']):
            s+=tx(x(j*2048+1024),90,name,14,'middle')
        for j in (0,2048,4096,6144):s+=tx(x(j),306,j,14,'middle')
        z=np.array(Z['Motion16']['Ordered']['curve'])
        for j,col in [(5,blue),(1,red),(0,teal)]:
            s+=ln('M'+'L'.join(f'{x(256*i+128)} {y(v)}' for i,v in enumerate(100*(1-z[:,j]/z[:,9]))),col,3)
        s+=tx(277,330,'Scan number · Motion with 16 arrivals',16,'middle')
    return s+'</g></svg>'
def interval(a):
    return f'{a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}]'
def columns(title,keys,fn):
    return table([title,*cases.values()],[[label,*[fn(k,j) for k in cases]] for label,j in keys])
def copy(name):
    return [(k,k) for k in name]
def main_text():
    o=lambda k:Z[k]['Ordered']
    life=lambda k:o(k)['Life']
    saving=lambda k,j:interval(life(k)['stats'][j])
    scores=columns('Lifetime · % saved',copy([j for j in NAMES if j not in ('Old','Zero')]),saving)
    details=columns('Value over comparator · pp',copy(NAMES[1:9]),lambda k,j:interval(life(k)['vs'][j]))
    details+=columns('Value · % saved',copy([a for a in o('Motion16') if a!='curve']),lambda k,j:interval(o(k)[j]['stats']['Value']))
    details+=columns('Value vs Random · pp',copy(['StartLate','SwapLate','ReturnLate']),lambda k,j:interval(o(k)[j]['vs']['Random']))
    details+=columns('Across vs Random · pp',copy(['Life','SwapLate','ReturnLate']),lambda k,j:interval(o(k)[j]['transfer']))
    details+=columns('Old · % saved',copy(['SwapLate','ReturnLate']),lambda k,j:interval(o(k)[j]['stats']['Old']))
    checks=columns('Value over Random · pp',[('Ordered',0),('Shuffled',1),('Difference',2)],lambda k,j:interval(Z[k]['continuity'] if j==2 else Z[k][['Ordered','Shuffled'][j]]['Life']['vs']['Random']))
    traffic=columns('Share of scans · %',[('Kept useful item',0),('Fetched useful item',1),('Incorrect match · all',2),('Random kept useful',3),('Count kept useful',4)],lambda k,j:f"{[o(k)['Useful']['means']['kept'][0],o(k)['Useful']['means']['hit'][0],life(k)['means']['false'][0],o(k)['Useful']['means']['kept'][5],o(k)['Useful']['means']['kept'][1]][j]:.1f}")
    withdraw=columns('Reversed · % saved',[('Live donor',3),('Fixed retention',0),('Fixed reader',1),('Both fixed',2),('Random',4),('Both fixed on return',5)],lambda k,j:interval(X[k]['ReturnLate' if j==5 else 'SwapLate']['stats'][2 if j==5 else j]))
    return dict(scores=scores,details=details,checks=checks,traffic=traffic,withdraw=withdraw)
def samples(a,r):
    pred=predictions(a,r)
    mse=((a['target'][:,None]-pred)**2).mean(2)
    keep=r['keep']
    t=np.arange(N);truth=a['requested'];i=a['signal']
    def first(mask):
        return np.flatnonzero(mask)[0]
    rows=[]
    for label,j in [('Useful hit',first((t>=1500)&i&(r['win'][:,0]==truth))),
                    ('Early error',int(2048+np.argmax(mse[2048:2304,0]))),
                    ('Missed useful item',first((t>=3072)&i&~keep[t,0,truth])),
                    ('After adaptation',first((t>=3500)&i&(r['win'][:,0]==truth))),
                    ('Incorrect match',first((t>=4096)&(r['win'][:,0]>=0)&(r['win'][:,0]!=truth))),
                    ('Return',first((t>=5620)&i&(r['win'][:,0]==truth))),
                    ('Largest Value loss',np.argmax(mse[:,0]))]:
        slots=[(np.flatnonzero(v)+1).tolist() for v in keep[j]]
        win=(r['win'][j].astype(int)+1).tolist()
        rows.append(dict(t=int(j),label=label,kept=slots[:7]+[list(range(1,a['content'].shape[1]+1)),[],[],slots[0],slots[7]],
                         win=win[:8]+[0,0,win[0],win[8]],pred=pred[j].tolist(),target=a['target'][j].tolist(),
                         useful=bool(i[j]),which=int(truth[j])+1,tag=a['tag'][j].tolist(),key=a['key'][j].tolist(),
                         x=a['content'][j].tolist(),request=a['request'][j].tolist(),f=r['forecast'][j].tolist()))
    return rows
def payload():
    data={}
    for n in SIZES:
        for d,name in enumerate(DOM):
            dst=data[name+str(n)]=[]
            for s in SEEDS:
                base=draw(s,n,d)
                dst.append([samples(reorder(base,b),read(s,n,d,b)) for b in range(2)])
    return dict(cases=data,models=NAMES)
if __name__=='__main__':render(BASE,fig(False),payload(),alt=fig(True),**main_text())
