from score import *
from reports.notebook import render,table
Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
labels=['Text · 4','Ink · 4','Text · 12','Ink · 12']
teal='#006e6a';rust='#b84425';ink='#122e38'
def chart(write=False):
    title='Lifetime gain from changing writes' if write else 'Error saved on delayed returns'
    names=['Read','MatchRead'] if write else ['vs local memory','vs one pooled fit']
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 525 320" width="525" height="320" role="img"><title>{title}</title><rect width="525" height="320" rx="7" fill="#edf2ee"/><g font-family="Arial,sans-serif" font-size="15" fill="{ink}">'
    def line(x,y,u,v,c='#c9d8d4',w=1):return f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}"/>'
    def txt(x,y,v,size=15,anchor='start'):return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{v}</text>'
    svg+=txt(18,32,title,22)
    scale=lambda v:218+1610*v if write else 357+266*v
    for tick in ([-.05,0,.05,.1,.15] if write else [-.8,-.6,-.4,-.2,0,.2,.4]):
        x=scale(tick)
        svg+=line(x,78,x,277,ink if tick==0 else '#c9d8d4')+txt(x,299,tick,14,'middle')
    for j,c in enumerate([teal,rust]):
        x=21+j*220;svg+=line(x,58,x+25,58,c,4)+txt(x+35,63,names[j])
        for i,(lab,z) in enumerate(zip(labels,Z.values())):
            y=103+i*48
            if j==0:svg+=txt(15,y+5,lab)
            w,k=('Life',['vsRead','vsMatchRead'][j]) if write else ('Lag',['vsLocal','vsPool'][j])
            a,b,d=map(scale,z[w]['Hidden'][k][0][:3]);y+=j*16-8
            svg+=line(b,y,d,y,c,2)+f'<circle cx="{a}" cy="{y}" r="5" fill="{c}"/>'
            assert 100<b<d<515,(lab,b,d)
    return svg+'</g></svg>'
def ci(v,d=4):return f'{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]'
def make(rows):return table(['Comparison',*labels],rows)
def contrasts(rows):
    return make([[lab,*[ci(v[w]['Hidden'][k][p]) for v in Z.values()]] for lab,w,k,p in rows])
def means(w='Life',cond=0,f='Hidden'):
    return make([[name,*[f"{v[w][f]['means'][cond][i]:.4f}" for v in Z.values()]] for i,name in enumerate(NAMES)])
def explore(rows):return make([[lab,*[ci(pair[p][w][k],5 if k=='write' else 4) for pair in D.values()]] for lab,w,k,p in rows])
rows=[(m,'Life','vs'+m,0) for m in NAMES[1:]]+[('Read over Solo','Life','ReadSolo',0),('Told over Pool','Life','ToldPool',0)]
condition=contrasts([('Independent · Local','Life','vsLocal',1),('Linked less Independent · Local','Life','vsLocal',2),('Private onset · Local','Private','vsLocal',0),
    ('Lag · Local','Lag','vsLocal',0),('Lag · Pool','Lag','vsPool',0),('All returns · Read','Return','vsRead',0),('New combinations · Shared','Novel','vsShared',0)])
diagnosis=explore([('Advice · lifetime','Life','advice',0),('Advice · lag','Lag','advice',0),('Advice · private','Private','advice',0),
                    ('Advice · independent lifetime','Life','advice',1),('Previous write · lifetime','Life','write',0),('Previous write · lag','Lag','write',0),
                    ('Best map · lifetime','Life','best',0)])
counts=make([[w+' · '+q,*[sum(z[w]['count'][j]) for z in Z.values()]] for w in Z['Text4'] for j,q in enumerate(['Linked','Independent'])])
windows=make([[w+' · '+k,*[f"{z[w]['Hidden']['means'][0][NAMES.index(k)]:.4f}" for z in Z.values()]] for w in Z['Text4'] for k in ['Joint','Local','Pool']])
changes=make([[lab,*[f"{v['Life'][k]['means'][0][0]:.2%}" for v in Z.values()]] for lab,k in [('Switch sensor','Switch'),('Switch write','WriteChange'),('Read differs from last write','ReadChange'),('Overrule local evidence','Override')]])
samples={}
for i in range(4):
    for e in json.loads((BASE/f'examples{i}.json').read_text()):
        key='-'.join(map(str,[i,e['seed'],e['site']%2,e['event']]))
        assert key not in samples
        samples[key]=e
render(BASE,chart(),dict(samples=samples,names=NAMES),second=chart(True),primary=contrasts(rows),condition=condition,linked=means(),independent=means(cond=1),
       full=means(f='Full'),windows=windows,counts=counts,diag=diagnosis,changes=changes)
