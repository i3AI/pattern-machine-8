from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
R=json.loads((BASE/'rotation.json').read_text())
def ci(x):return f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
def chart(d):
    title=['Text · error saved vs Fixed (%)','Handwriting · error saved vs Fixed (%)'][d]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 264" width="500" height="264" role="img"><title>{title}</title><rect width="500" height="264" rx="8" fill="#e8efea"/><g fill="#122e38" font-family="Arial,sans-serif" font-size="15">'
    def t(x,y,s,size=15,anchor='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>'
    def line(x,y,x2,y2,c='#b9cbc7',w=1):return f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>'
    s+=t(18,30,title,21)
    a,b=(-.2,.12) if d==0 else (4,8)
    loc=lambda v:90+(v-a)/(b-a)*368
    for w in np.linspace(a,b,5):
        x=loc(w)
        s+=line(x,76,x,225,'#587a80' if abs(w)<.00001 else '#c4d5cf')+t(x,247,f'{w:.2f}' if not d else f'{w:g}',14,'middle')
    for j,(key,color) in enumerate([('individual','#006e6a'),('ensemble','#b84425')]):
        x=21+j*235
        s+=line(x,54,x+22,54,color,4)+t(x+31,59,['Per unit','Average per channel'][j])
        for i,n in enumerate(SIZES):
            v=Z[f'{n}-{d}'][key]['Fixed']
            y=99+51*i
            if not j:s+=t(14,y+5,f'{n} units')
            m,low,high=[loc(v[f]) for f in ('mean','lo','hi')]
            assert 79<low<high<490,(d,n,low,high)
            y+=16*j-8
            s+=line(low,y,high,y,color,2)+f'<circle cx="{m}" cy="{y}" r="5" fill="{color}"/>'
    return s+'</g></svg>'
def sample(k,n,o,a):
    x=experience(k,o)
    p=a[f'ex{o}']
    t=[]
    for j in range(4):
        b=j*L
        y=x[b+1:b+L,0]
        e=(p[:,b:b+L-1,0]-y)**2
        t+=list(b+np.array([0,63,127,4095,8190,np.argmax(e[0]-e[4])]))
    return dict(t=tostr(t),obs=x[t].tolist(),y=x[np.array(t)+1,0].tolist(),
                pred=p[:,t,0].T.tolist(),msg=p[:,t,1].T.tolist(),peer=a['edge'][0].tolist(),
                code=a[f'log{o}'][np.array(t)//64,0].tolist())
def tostr(t):return [int(i) for i in t]
def main():
    samples={}
    for n in SIZES:
        for k in range(12):
            a=load(k,n)
            for o in range(2):samples[f'{n}-{k}-{o}']=sample(k,n,o,a)
    def tab(rows):return table(['Comparison','Text','Handwriting'],rows)
    mainrows=[[name,*[ci(Z[f'128-{d}']['individual'][name]) for d in (0,1)]] for name in NAMES[1:]]
    transfer=tab([[label,*[ci(Z[f'128-{d}']['return_vs_solo'][key]) for d in range(2)]] for label,key in [('First 128','early'),('All 8,191','all'),('Final 512','late')]])
    swap=tab([[lab,*[ci(R[f'{d}-{key}']) for d in range(2)]] for lab,key in [('Learned trajectories','live'),('Initial codes only','fixed'),('Adjusted difference','adjusted')]])
    scale=tab([[str(n)+' units · '+key,*[ci(Z[f'{n}-{d}'][key]['Fixed']) for d in range(2)]] for key in ['individual','ensemble'] for n in SIZES]+[['128 minus 8 · '+key,*[ci(Z[f'grow-{key}-{d}']) for d in range(2)]] for key in ['individual','ensemble']])
    render(BASE,chart(1),dict(z=Z,s=samples,names=NAMES),textchart=chart(0),compare=tab(mainrows),scale=scale,transfer=transfer,swap=swap)
if __name__=='__main__':main()
