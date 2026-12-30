from score import *
from reports.notebook import render,table,bars
Z=json.loads((BASE/'summary.json').read_text())
D=json.loads((BASE/'diagnosis.json').read_text())
def ci(a):
    return f"{a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]"
def num(a):
    return f"{a['mean']:.3f}"
def records(i):
    a=load(i);k,n=cfg(i)
    out={key:a[key].tolist() for key in ('x','p','y','t','cutp')}
    with np.load(BASE/f'twins{n}.npz') as f:
        for key in ('actual','pred'):
            out[key]=f[key][k,:,:,:,0,0].transpose(2,1,0).tolist()
    return out

def main():
    results=[];contrasts=[];cuts=[];internal=[];diag=[];hist=[];growth=[];extras=[]
    for n in ['16','80']:
        z=Z[n];d=D[n];q=z['Four late']
        for m,name in enumerate(NAMES):
            results.append([n,name,ci(q['far mse'][m]),num(q['far sign'][m]),num(q['short mse'][m]),num(q['all mse'][m]),ci(z['Long late']['far mse'][m])])
            hist.append([n,name,*[num(z[v]['far mse'][m]) for v in ('First late','Return entry','Return early','Return late')],*[num(z[v]['all mse'][m]) for v in ('Text all','Ink all','Life')]])
            for v in ['Four late','Long late']:
                row=z[v]
                if m:
                    a=row['far mse gain'][m]
                    contrasts.append([n,v,name,ci(a),a['wins'],round(a['median'],4),f"{a['worst']:.4f} · {a['seed']}"])
                if depth(m):
                    cuts.append([n,v,name,*[ci(row['far mse cut'+str(l)][m]) if depth(m)>l else '—' for l in range(2)]])
            if m in (1,2,3):
                for level in ('0','1'):
                    internal.append([n,name,['Middle','Top'][int(level)],*[num(q[key+level][m]) for key in STATS]])
                diag.append([n,name,*[num(d[key][m]) for key in ('power','own','other')],ci(d['gap'][m]),*[num(d[key][m]) for key in ('offset','divergence','variation','centered')]])
        for v in ('Four late','Long late'):
            extras.append([n,v,*[ci(z[v]['far mse other'][m]) for m in (1,3,4)]])
    for v in ('Four late','Long late'):
        growth.append([v,*[ci(Z['growth'][v]['far mse gain'][m]) for m in [7,4,6,5]]])
    colors=['#006e6a','#b84425','#b84425','#b84425','#51666a','#51666a','#51666a','#51666a']
    def plot(n):
        return bars('Listener error · '+n+' sensors',[(name,Z[n]['Four late']['far mse'][m]['mean'],colors[m]) for m,name in enumerate(NAMES)],1.08)
    render(BASE,plot('80'),dict(names=NAMES,visits=VISITS,runs=[records(i) for i in range(24)]),
        script=(BASE/'explore.js').read_text(),small=plot('16'),
        results=table(['Sites','Method','Four · error','Sign miss','Short','All','Eight · error'],results),
        contrasts=table(['Sites','Window','Against','Use savings','Wins / 12','Median','Worst · world'],contrasts),
        cuts=table(['Sites','Window','Method','Mute middle → bottom','Mute top → middle'],cuts),
        hist=table(['Sites','Method','First late','Return entry','Return early','Return late','Text','Ink','Lifetime'],hist),
        extras=table(['Sites','Window','Own − Both','Both − Remove','Flat − One'],extras),
        growth=table(['Window','Against Flat','Frozen','Delay','One'],growth),
        internal=table(['Sites','Method','Level','Zero','Zero*','Change²','Slope²','Gain × slope','Error','Error*','Sent²'],internal),
        diag=table(['Sites','Method','Zero','Same','Other','Other − same','Offset share','Divergence','Variation','Centered error'],diag))
if __name__=='__main__':main()
