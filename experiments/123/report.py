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
        path=[a['examples'][1,k,:4]];R=np.eye(4)
        for s in layers(n):
            path.append(R@f[s.start])
            if s.stop<n//2-1:R=R@a['sampleT'][k,s.start,1].T@np.eye(2,4)
        paths.append(np.array(path).T.tolist())
    return dict(curve=curve,t=t.tolist(),x=a['input'][:,:4].tolist(),y=a['target'][:,:4].tolist(),
        p=a['examples'][:,:,:4].tolist(),terms=paths)
def plot(title,visit,base,step,marginal=False):
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 355" width="520" height="355" role="img"><title>{title}</title><rect width="520" height="355" fill="#edf3f1" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="18" y="29" font-size="20" font-weight="bold">{title}</text>''']
    models=[0,1,2] if not marginal else [0,2,3,7,8]
    names=['Shared','Separate','Opposed'] if not marginal else [NAMES[m] for m in models]
    colors=['#b84425','#006e6a','#697682','#5942a0','#925b19']
    for j,m in enumerate(models):
        x=13+(103 if marginal else 162)*j
        out.append(f'<rect x="{x}" y="46" width="11" height="11" fill="{colors[models.index(m)]}"/><text x="{x+15}" y="57">{names[j]}</text>')
    y=lambda v:306-(v-base)*42/step
    for j in range(6):
        v=round(base+j*step,8) or 0.;h=y(v);color='#122e38' if v==0 else '#d3dedb'
        out.append(f'<path d="M54 {h}H502" stroke="{color}"/><text x="41" y="{h+5}" text-anchor="end">{v:g}</text>')
    for j,n in enumerate(sizes):
        x=126+j*149
        for b,m in enumerate(models):
            q=Z[n][visit if marginal else names[b]+' late']
            p=stat(np.subtract(q['net'][m]['values'],q['net'][1]['values'])) if marginal else q['cross'][0]
            l=x+(b-(len(models)-1)/2)*22
            a=y(p['mean']);lo=y(p['lo']);hi=y(p['hi'])
            out.append(f'<rect x="{l-9}" y="{min(a,y(0))}" width="18" height="{abs(y(0)-a)}" fill="{colors[models.index(m)]}"/><path d="M{l} {lo}V{hi}m-4 0h8M{l-4} {lo}h8" stroke="#122e38" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="336" text-anchor="middle">{n} sensors</text>')
    return ''.join(out)+'</g></svg>'
def main():
    primary=[];life=[];growth=[];inter=[];diagnosis=[];transfers=[];D=json.loads((BASE/"diagnosis.json").read_text())
    for n in sizes:
        z=Z[n]
        for name,row in D[n].items():
            diagnosis.append([n,name,*[ci(v) for v in row.values()]])
        for name in VISITS[-3:]:
            r=z[name+' late']
            transfers.append([n,name,*[ci(v) for v in r['cross']],*[ci(r[k][0]) if k in r else '—' for k in ('null','mean contrast')]])
        for w in ('Shared late','Separate late','Opposed late','Both late','Reverse late','A late','B late','Again late','Patch late','Switch late','Text2 whole','Ink2 whole','Life whole'):
            q=z[w]
            for m,name in enumerate(NAMES):
                v=q['diff'][m]
                primary.append([n,w,name,ci(q['net'][m]),ci(v),v['wins'],f"{v['median']:.4f}",f"{v['worst']:.4f} · {v['seed']}",*[ci(q[k][m]) if k in q else '—' for k in ('diff top','diff complement')]])
        for w,r in z.items():
            for key in r:
                if key.startswith('gain '):
                    k=key.split()[1]
                    inter.append([n,w,k,*[ci(r[a+' '+k][0]) for a in ('gain','term')],ci(r['overlap'][0])])
            for m,name in enumerate(NAMES):
                life.append([n,w,name,*[ci(r[key][m]) if key in r else '—' for key in ('loss','net','diff','top','diff top','old','new','complement','diff complement')]])
    wins=['Shared late','Separate late','Opposed late','A late','B late','Delay late','Over late','Patch late','Switch late','Both late','Reverse late','Life whole']
    for m,name in enumerate(NAMES):
        growth.append([name,*[ci(Z['growth'][w]['diff'][m]) for w in wins]])
    render(BASE,plot('Response to a change in the other relation',None,-.45,.15),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(36)]),small=plot('Opposed · saving over Base ↑','Opposed late',-.03,.03,True),script=(BASE/'explore.js').read_text(),
        effects=table(['Sensors','Visit','Mode','Fast','Mean','Top','Fixed','Signed vs |Separate|','Signed vs Mean'],transfers),
        diag=table(['Sensors','Last sample','Input retained','Target retained','Response bound'],diagnosis),
        results=table(['Sensors','Visit','Method','Net','Advantage','Wins','Median','Worst · world','Target advantage','Other directions'],primary),
        interventions=table(['Sensors','Visit','Level','Strength','Alone','Overlap cost · all levels'],inter),
        growth=table(['Method',*wins],growth),
        live=table(['Sensors','Window','Method','MSE','Net','Advantage','Target MSE','Target advantage','Original','Added','Other error','Other advantage'],life))
if __name__=='__main__':main()
