from diagnose import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
X=json.loads((BASE/'diagnosis.json').read_text())
labels=[f'{key[:-len(str(k))]} · {k*3//4}' for key,(k,d) in cases.items()]
ink='#122e38';red='#b84425';teal='#006e6a';blue='#536f94'
def tx(x,y,t,size=15,al='start'):
    return f'<text x="{x}" y="{y}" text-anchor="{al}" font-size="{size}">{t}</text>'
def ln(d,c,w=1):
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"/>'
def plot(probe=False):
    title='What if every target were visible?' if probe else 'Does the old forecast give a head start?'
    names=['Before the break','After return'] if probe else ['First 512','New individuals','Whole task']
    colors=[blue,red] if probe else [teal,blue,red]
    s=f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="350" viewBox="0 0 540 350" role="img"><title>{title}</title><rect width="540" height="350" rx="10" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="{ink}">'+tx(19,31,title,21)
    x=lambda v:474+1840*v if probe else 337+2760*v
    for j,label in enumerate(names):
        xx=25+j*(235 if probe else 164)
        s+=ln(f'M{xx} 54h21',colors[j],7)+tx(xx+28,59,label)
    for p in ([-.18,-.12,-.06,0] if probe else [-.06,-.03,0,.03,.06]):
        s+=ln(f'M{x(p)} 76V287',ink if not p else '#c2d5d1')+tx(x(p),306,p,14,'middle')
    for i,(key,name) in enumerate(zip(cases,labels)):
        yy=99+54*i
        s+=tx(107,yy+5,name,15,'end')
        for j,c in enumerate(colors):
            v,lo,hi=(X[key][['LinkedStart','Back'][j]]['againstRaw']['Reuse'] if probe else Z[key][['Early','LinkedStartFirst','Life'][j]]['Linked']['ReuseRaw'])[:3]
            y=yy+15*(j-(len(colors)-1)/2)
            s+=ln(f'M{x(0)} {y}H{x(v)}',c,10)+ln(f'M{x(lo)} {y-4}v8m0 -4H{x(hi)}m0 -4v8',ink,1.4)
    return s+tx(270,335,'Regret saved by Reuse over Raw',16,'middle')+'</g></svg>'
def fmt(x):
    return f'{x[0]:.4f} [{x[1]:.4f}, {x[2]:.4f}]'
def block(title,rows,fn):
    return table([title,*labels],[[r,*[fn(k,j) for k in cases]] for j,r in enumerate(rows)])
def comp(title,rows):
    return block(title,[r[0] for r in rows],lambda k,j:fmt(Z[k][rows[j][1]][rows[j][2]][rows[j][3]]))
def tables():
    early=comp('First 512 decisions',[(m,'Early','Linked','Reuse'+m) for m in ['Raw','Matched','Random','Private','Blank','Frozen']]+[
        ('Given vs Blank','Early','Linked','GivenBlank'),('Raw · Unrelated','Early','Unrelated','ReuseRaw'),
        ('Raw · difference','Early','Difference','ReuseRaw')])
    windows=comp('Reuse vs Raw',[(w,w,'Linked','ReuseRaw') for w in ['EarlyFirst','LinkedStartFirst','LinkedStart','Entry','Broken','LateBroken','Immediate','BackFirst','Back','LateBack','Life']]+
        [('Life · Unrelated','Life','Unrelated','ReuseRaw'),('Reuse vs Matched · life','Life','Linked','ReuseMatched'),('Reuse vs Old · Immediate','Immediate','Linked','ReuseOld')])
    source=comp('Source · Shared',[(w+' · '+label,'Source'+w,'Primary',p) for w,label,p in [
        ('Life','Direct vs Recent','DirectRecent'),('First','Direct vs Recent','DirectRecent'),('Updated','Direct vs DOnly','DirectDOnly'),
        ('Change','DOld vs Recent','DOldRecent'),('Return','DOld vs Recent','DOldRecent')]])
    source+=block('Work loss / energy',['Life','First','Updated','Change','Return'],lambda k,j:' / '.join(
        f"{Z[k]['Source'+['Life','First','Updated','Change','Return'][j]]['means'][kind]:.3f}" for kind in ['work','energy']))
    probes=''
    for w in ['LinkedStart','Back']:
        probes+=block(w+' · mean regret',['Count',*MODELS],lambda k,j:f"{X[k][w]['means'][j]:.4f}")
    detail=''
    for w in Z['Motion8']:
        src=w.startswith('Source')
        detail+='<details><summary>'+w+'</summary>'
        if src:
            detail+=block('Mean regret',prior.NAMES[:len(Z['Tone8'][w]['means']['regret'])],lambda k,j:f"{Z[k][w]['means']['regret'][j]:.4f}")
        else:
            for i,v in enumerate(['Linked','Unrelated']):
                detail+=block(v,NAMES[:len(Z['Tone8'][w]['means']['regret'][i])],lambda k,j:' / '.join(
                    f"{Z[k][w]['means'][field][i][j]:.4f}" for field in ['regret','reward','mse']))
        detail+='</details>'
    def count(k,j):
        rec=list(Z[k].values())[j]['means']
        return f"{rec['count']:.1f}"+(f" / {rec['observed']:.1f}" if 'observed' in rec else '')
    counts=block('Choices / feedback',Z['Motion8'].keys(),count)
    return dict(early=early,windows=windows,source=source,probes=probes,counts=counts,detail=detail)
if __name__=='__main__':
    data=dict(cases=json.loads((BASE/'examples.json').read_text()),labels=labels,models=NAMES)
    render(BASE,plot(),data,alt=plot(True),**tables())
