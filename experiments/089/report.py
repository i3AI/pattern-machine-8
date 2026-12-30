from score import *
from reports.notebook import table,render
z,diagnosis,samples=[json.loads((BASE/(s+'.json')).read_text()) for s in ('summary','diagnosis','examples')]
labels=['Text · 2k','Ink · 2k','Text · 8k','Ink · 8k']
teal='#006e6a';red='#b84425';ink='#122e38'
def chart(recovery):
    title='Extra error on return (%)' if recovery else 'Effect of choosing a reading (×1,000)'
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 316" width="510" height="316" role="img"><title>{title}</title><rect width="510" height="316" fill="#edf2ee" rx="8"/><g fill="{ink}" font-family="Arial,sans-serif" font-size="15">'
    def line(x,y,x2,y2,color='#c8d7d2',w=1):
        return f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{w}"/>'
    def txt(x,y,s,anchor='start',size=15):
        return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{s}</text>'
    svg+=txt(19,31,title,size=22)
    scale=lambda x:159+14*x if recovery else 280+16*x
    ticks=[-2,0,5,10,15,20] if recovery else [-10,-5,0,5,10]
    for t in ticks:
        x=scale(t);svg+=line(x,77,x,278,ink if t==0 else '#c8d7d2')+txt(x,300,t,'middle')
    for j,(name,color) in enumerate(zip(['Whole return','Final 512'] if recovery else ['Hidden reading','Full vector'],[teal,red])):
        x=20+j*238;svg+=line(x,56,x+20,56,color,4)+txt(x+29,61,name)
        for i,(lab,data) in enumerate(zip(labels,z.values())):
            y=99+i*50
            if j==0:svg+=txt(16,y+5,lab)
            stat=data[['Return','End'][j]]['Hidden']['Cost'] if recovery else data['Both'][['Hidden','Full'][j]]['Uniform']
            a,lo,hi=[scale(v*(1 if recovery else 1000)) for v in stat[:3]]
            y+=j*16-8;svg+=line(lo,y,hi,y,color,2)+f'<circle cx="{a}" cy="{y}" r="5" fill="{color}"/>'
    return svg+'</g></svg>'
def ci(stat,precision=4):
    a,b,c=stat[:3]
    return f'{a:+.{precision}f} [{b:+.{precision}f}, {c:+.{precision}f}]'
def make(rows):return table(['Comparison',*labels],rows)
effect=make([[key,*[ci(v['Both']['Hidden'][key]) for v in z.values()]] for key in POOL[1:]]+[
    ['Full · Uniform',*[ci(v['Both']['Full']['Uniform']) for v in z.values()]]])
def means(field,window='Both'):
    return make([[name,*[f"{v[window][field]['means'][i]:.5f}" for v in z.values()]] for i,name in enumerate(POOL[:len(z['Text2048'][window][field]['means'])])])
ret=make([[key,*[ci(v[key]['Hidden']['Cost'],2) for v in z.values()]] for key in ['First','Return','Early','End']])
tag=make([[key,*[ci(v[key]['saved']) for v in diagnosis.values()]] for key in ['Return','Early','End']])
order=make([[f'{name} · {lab}',*[f"{v['Both']['Hidden']['by_order'][d][j]:.5f}" for v in z.values()]] for j,name in enumerate(POOL) for d,lab in enumerate(['text first','ink first'])])
rates=make([[f'Joint · channel {j+1}',*[f"{v['Both']['Frequency']['means'][0][j]:.1%}" for v in z.values()]] for j in range(8)]+[[name+' · changes',*[f"{v['Both']['Switch']['means'][j]:.1%}" for v in z.values()]] for j,name in enumerate(NAMES[:5])])
scale=json.loads((BASE/'scale.json').read_text())
scaletable=table(['Change at longer exposure','Text','Ink'],[[lab,*[ci(scale[src][k],2 if k=='cost' else 5) for src in ('Text','Ink')]] for k,lab in [('error','Joint error'),('overUniform','Choice gain vs Uniform'),('overRandom','Lifetime gain vs Random'),('cost','Return cost · points')]])
render(BASE,chart(False),scale=scaletable,payload=dict(names=NAMES,samples=samples),recovery=chart(True),effect=effect,ret=ret,tag=tag,order=order,rates=rates,
       means=means('Hidden'),unseen=means('Unseen'),full=means('Full'),first=means('Hidden','First'),back=means('Hidden','Return'))
