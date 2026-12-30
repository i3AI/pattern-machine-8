from score import *
from reports.notebook import table,render
Z=json.loads((BASE/'summary.json').read_text())
def ci(v):return f"{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
def num(v):return f"{v['mean']:.4f}"
sizes=['8','32','128']
def records(i):
    a=load(i);t=a['time'];n=cfg(i)[1];curve=[];paths=[]
    for lo,hi in zip(cut(i),cut(i)[1:]):
        count=np.full((hi-lo)//512,512);count[-1]-=1
        curve.append((a['loss'][:,lo//B:hi//B].reshape(9,-1,16).sum(2)/count/n).tolist())
    for k,l in enumerate(t):
        f=a['terms'][k]
        # First four sensors lie under the first child at every level.
        path=[a['examples'][8,k,:4]];R=np.eye(4)
        for s in layers(n):
            path.append(R@f[s.start])
            if s.stop<n//2-1:R=R@a['sampleT'][0,k,s.start,1].T@np.eye(2,4)
        paths.append(np.array(path).T.tolist())
    examples={}
    for j in CHANGES:
        start=cut(i)[j]//512
        for k in (5*j,5*j+2,5*j+3,5*j+4):
            f=t[k]//512
            actual=signs(i,j)[(f-start)*512:(f-start+1)*512].reshape(16,32,2).mean(1)
            examples[str(k)]=dict(frame=int(f-start),actual=actual.T.tolist(),
                retained=a['retained'][:,f].tolist(),
                s=a['states'][:,16*f:16*(f+1)].transpose(0,2,1).tolist())
    return dict(context=examples,curve=curve,t=t.tolist(),x=a['input'][:,:4].tolist(),y=a['target'][:,:4].tolist(),
        p=a['examples'][:,:,:4].tolist(),terms=paths)
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,2,4]
    names=[NAMES[m] for m in models]
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=13+126*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[models.index(m)]}"/><text x="{x+15}" y="57">{names[j]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8) or 0.;h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M54 {h}H502" stroke="{color}"/><text x="41" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            q=Z[n][visit]
            p=q['input'][m] if marginal else q['net'][m]
            l=x+(b-(len(models)-1)/2)*22
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-9}" y="{min(a,y(0))}" width="18" height="{abs(y(0)-a)}" fill="{colors[models.index(m)]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    primary=[];life=[];growth=[];measure=[]
    for n in sizes:
        z=Z[n]
        for w in ('Vanish late','Move late','Diverge late','Reacquire late','Halves late','Shared late','Separate late','Opposed late','A late','B late','Again late','Both late','Reverse late','Text2 whole','Ink2 whole','Life whole'):
            q=z[w]
            for m,name in enumerate(NAMES):
                v=q['diff'][m]
                primary.append([n,w,name,ci(q['net'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}",*[ci(q[k][m]) if k in q else '—' for k in ('diff top','diff complement')]])
        for w,r in z.items():
            if 'input' in r:
                for m,name in enumerate(NAMES[:5]):
                    measure.append([n,w,name,*[ci(r[k][m]) if k in r else '—' for k in ('input','target','half corr','root corr','half count')]])
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r else '—' for key in ('loss','net','diff','top','diff top','old','new','complement','diff complement')]])
    wins=['Vanish late','Move late','Diverge late','Shared late','Separate late','Opposed late','A late','B late','Again late','Both late','Reverse late','Life whole']
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w]['diff'][m]) for w in wins]])
    render(BASE,plot('Vanish · saving over Zero ↑','Vanish late',-.2,.2),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('Vanish · input retained ↑','Vanish late',0,.2,True),script=(BASE/'explore.js').read_text(),
        diag=table(['Sensors','Window','Method','Input retained','Target retained','Half sites','Top site','Count'],measure),
        results=table(['Sensors','Visit','Method','Net','Advantage','Wins','Median','Worst · world','Target advantage','Other directions'],primary),
        growth=table(['Method',*wins],growth),
        live=table(['Sensors','Window','Method','MSE','Net','Advantage','Target MSE','Target advantage','Original','Added','Other error','Other advantage'],life))
if __name__=='__main__':main()
