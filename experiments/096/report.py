from score import *
from reports.notebook import render,table
Z=json.loads((BASE/'summary.json').read_text())
R=json.loads((BASE/'swap.json').read_text())
def ci(v):return f"{v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"
def plot(key):
    title={'far':'Distant choice','near':'Short route'}[key]+' · error saved (%)'
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 318" width="500" height="318" role="img"><title>{title}</title><rect width="500" height="318" rx="9" fill="#e7efea"/><g font-family="Arial,sans-serif" fill="#122e38" font-size="15">'
    def line(x,y,u,v,c,w):return f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,label,size=15,align='start'):return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{label}</text>'
    s+=txt(18,30,title,21)
    loc=lambda x:112+5.4*x
    for t in [0,20,40,60]:
        x=loc(t)
        s+=line(x,72,x,281,'#c8d6d2' if t else '#7c9797',1)+txt(x,302,t,15,'middle')
    for j,c in enumerate(['#b24a26','#006e6a']):
        x=20+j*208
        s+=line(x,54,x+22,54,c,4)+txt(x+34,59,['Width 2','Width 8'][j])
        for i,name in enumerate(['Orth','Linear','Rows','Fixed','Local','Parallel','Bypass']):
            y=87+i*30
            if not j:s+=txt(16,y+5,name)
            v=Z[str(W[j])][key]['gains'][name]
            lo,mid,hi=[loc(v[a]) for a in ['lo','mean','hi']]
            y+=6 if j else -6
            s+=line(lo,y,hi,y,c,2.6)+f'<circle cx="{mid}" cy="{y}" r="4" fill="{c}"/>'
    return s+'</g></svg>'
def main():
    samples=[]
    for i in range(48):
        a=load(i)
        samples.append(dict(t=a['t'].tolist(),obs=a['obs'][:,[0,6,5]].tolist(),y=a['y'][:,[0,6,5]].tolist(),
                            ref=a['ref'][:,[0,6,5]].tolist(),pred=a['examples'][...,0].transpose(1,2,0).tolist()))
    v=Z['8']
    labels=['far','near','other','ring','text','ink']
    rows=['Distant choice','Short route','Other sites','Whole ring','Text','Handwriting']
    table1=table(['Forecast','Width 2','Width 8','Growth · points'],[[label,ci(Z['2'][k]['gains']['Orth']),ci(v[k]['gains']['Orth']),ci(Z['grow-'+k]) if 'grow-'+k in Z else '—'] for k,label in zip(labels,rows)])
    visits=table(['Forecast','First visit','Return','First 128 back','Last 2,048 back'],[[label,ci(w['all'][0]),ci(w['all'][2]),ci(w['early'][2]),ci(w['late'][2])] for k,label in zip(labels,rows) for w in [v[k]['visit']]])
    effect=table(['Sign flipped','Sent Δ²','Arrived Δ²','Exposed Δ²','Forecast Δ²','Extra MSE'],[[name,*[f'{x:.4f}' for x in row]] for name,row in zip(['Selected','Unused','Short'],v['intervention'][0])])
    swaptable=table(['Intervention','Actual target','Other target','Other · signs differ'],[[lab,*[f'{x:.4f}' for x in a],f'{b[1]:.4f}'] for lab,a,b in zip(['Live','Swap at cue','Swap next site','Flip cue reading'],R['8']['all']['mse'],R['8']['disagree']['mse'])])
    render(BASE,plot('far'),dict(z=Z,s=samples,r=R,names=NAMES),near=plot('near'),results=table1,visits=visits,effect=effect,swaptable=swaptable)
if __name__=='__main__':main()
