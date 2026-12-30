from score import *
from reports.notebook import render,table,bars
Z=json.loads((BASE/'summary.json').read_text())
D=json.loads((BASE/'diagnosis.json').read_text())
def ci(a):
    return f"{a['mean']:.4f} [{a['lo']:.4f}, {a['hi']:.4f}]"
def records(i):
    s=load(i);data={k:s[k].tolist() for k in ('t','x','p','y')}
    out=[]
    q=s['cases'];b,r,d,w,slot=s['spec'].T
    for j in range(3):
        for u in [4,8]:
            hits=np.flatnonzero((b>=64*CUT[2*j])&(b<64*CUT[2*j+1])&(d==u))
            targets=s['label'][hits,3]
            v=s['label'][hits,:3]
            idx=((v+1)@[4,2,1]/2).astype(int)
            bad=(q[0,hits,idx]-targets)**2
            late=hits[b[hits]>=64*(CUT[2*j+1]-32)]
            fail=late[np.argmax(bad[-len(late):])]
            for a in (hits[0],late[0],fail):
                out.append(dict(idx=int(a),b=int(b[a]),r=int(r[a]),d=int(u),w=int(w[a]),
                    lab=s['label'][a].tolist(),y=q[:,a,:8].tolist(),reset=q[[0,5],a,8:16].tolist()))
    data['trials']=out
    return data
def main():
    rows=[];primary=[];claims=[];life=[];cells=[];diagnosis=[];hist=[]
    for size,nm in [(32,'small'),(64,'large')]:
        z=Z[nm];u=z['w8 late']
        for m,label in enumerate(NAMES):
            rows.append([size,label,ci(u['loss'][m]),ci(u['I'][m]),*[f"{z[t+' late']['action'][m]['mean']:.1%}" for t in ['4/4','8/8']]])
        for label,f,j in [('vs Frozen','loss gain',1),('vs Delay','loss gain',2),('vs Bank','loss gain',3),('vs Input','loss gain',4),('Joint vs Global','loss joint',0),('Cue benefit vs Input','I gain',4),('Cue benefit lost on reset','drop',0)]:
            v=u[f][j]
            primary.append([size,label,ci(v),v['wins'],round(v['median'],5),f"{v['worst']:.5f} · {v['seed']}"])
        for k in ['4/4','4/8','8/4','8/8']:
            y=z[k+' late']
            claims.append([size,k,*[f"{y['loss'][j]['mean']:.4f}" for j in (0,1,3,4,5,6)],ci(y['I'][0]),ci(y['drop'][0])])
            cells.append([size,k,*[f"{y['cue'][j]['mean']:.4f}" for j in (0,1,2)],ci(y['cue'][3]),ci(y['rest'][3])])
            diagnosis.append([size,k,*[ci(t) for t in D[nm][k]['diff']]])
        for t in ['w4 late','short late','Text population','Ink population','Life']:
            life.append([size,t,*[f"{v['mean']:.4f}" for v in z[t]['loss']],ci(z[t]['loss gain'][4])])
        for v in ('First','Middle','Return'):
            for t in ('entry','early','late','all'):
                a=z[v+' '+t+' far']
                hist.append([size,v,t,*[f"{a['loss'][j]['mean']:.4f}" for j in (0,1,3,4,5,6)],f"{a['wrong'][0]['mean']:.1%}"])
    colors=['#b84425','#64717c','#315878','#006e6a']
    def plot(k,label):
        return bars(label,[(NAMES[m],Z['large'][k+' late']['loss'][m]['mean'],c) for m,c in zip([0,1,3,4],colors)],1.05)
    render(BASE,plot('w8','Late error · longer cue wait · 64 sites'),
        dict(names=NAMES,runs=[records(i) for i in range(24)]),script=(BASE/'explore.js').read_text(),
        plot=plot('8/8','Late error · eight links, long wait · 64 sites'),
        results=table(['Sites','Model','Error','Cue benefit I','4/4 goal','8/8 goal'],rows),
        primary=table(['Sites','Paired contrast','Saving or effect','Wins / 12','Median','Worst · world'],primary),
        claims=table(['Sites','d/w','Learn','Frozen','Bank','Input','Joint','Global','Learn I','Lost I on reset'],claims),
        energy=table(['Sites','d/w','Initial','Learn','Joint','Learn change','Other sites change'],cells),
        life=table(['Sites','Window',*NAMES,'Learn saving vs Input'],life),
        history=table(['Sites','Visit','Window','Learn','Frozen','Bank','Input','Joint','Global','Learn sign error'],hist),
        diagnosis=table(['Sites','d/w','Additive benefit','Cue benefit','Other cost','Total error'],diagnosis))
if __name__=='__main__':main()
