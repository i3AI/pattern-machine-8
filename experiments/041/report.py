from run import *
import json
from reports.notebook import render,table
r=json.loads((BASE/'summary.json').read_text())
def pct(x):return f'{100*x:.2f}%'
def ci(v):return f'{100*v[0]:.2f} [{100*v[1]:.2f}, {100*v[2]:.2f}]'
def stat(c,k,j=1,order='real'):return r[c][order]['stats'][k][j]
def row(title,k,j=1,order='real'):return [title,*[ci(stat(c,k,j,order)) for c in CASES]]
colors=['#006e6a','#b84425']
def svg(title,sub,ht=326):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="{ht}" viewBox="0 0 520 {ht}" role="img"><title>{title}</title><rect width="520" height="{ht}" rx="9" fill="#eef3ef"/><g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16"><text x="17" y="30" font-size="20" font-weight="bold">{title}</text><text x="17" y="56">{sub}</text>'''
def close(s):
    for i,c in enumerate(CASES):
        x=110+169*i
        s+=f'<rect x="{x}" y="301" height="12" width="22" fill="{colors[i]}"/><text x="{x+30}" y="313">{c}</text>'
    return s+'</g></svg>'
def bars(transfer):
    s=svg('How much travels across domains?' if transfer else 'Three familiar peers, first time together',
          'Error saved over private history · later new groups' if transfer else 'Error saved over private history · new groups')
    labels=['Live','Old','Across'] if transfer else ['Rank','First','Sum','Direct']
    for i in range(6):
        x=100+66*i
        s+=f'<path d="M{x} 76V263" stroke="#bdcfc9"/><text x="{x}" y="284" text-anchor="middle">{10*i}%</text>'
    for j,m in enumerate([1,9,11] if transfer else [1,3,2,6]):
        y=80+j*(64 if transfer else 46)
        s+=f'<text x="14" y="{y+24}">{labels[j]}</text>'
        for k,c in enumerate(CASES):
            v,l,h=stat(c,'after' if transfer else 'novel',m)[:3]
            b=y+19*k
            s+=f'<rect x="100" y="{b}" width="{660*v}" height="14" fill="{colors[k]}"/><path d="M{100+l*660} {b+7}H{100+h*660}m0 -4v8M{100+l*660} {b+3}v8" stroke="#122e38" stroke-width="2"/><text x="{110+h*660}" y="{b+13}">{v:.1%}</text>'
    return close(s)
ordinary=table(['Method','Springs lifetime','Traffic lifetime','Springs new','Traffic new'],
               [[n,*[pct(stat(c,k,j)[0]) for k in ('life','novel') for c in CASES]] for j,n in enumerate(METHODS[:8])])
phases=table(['Rank · % saved [95%]',*CASES],
 [row(n,k) for n,k in [('All','life'),('Fluctuation contribution','variance'),('Novel','novel'),
 ('First issue on novel sets','issue'),('Novel with new leading pair','pair'),
 ('Novel with physical neighbors first','novelNeighbors'),('First changed block','change'),('First 4 changed','earlyChange'),
 ('Last 16 changed','late'),('First restored block','return'),('First 4 restored','earlyReturn'),('Last 16 restored','final')]]
 +[row('Shuffle','life',1,'shuffled'),row('Old reader at end','final',9)])
gaps=table(['Paired advantage in points [95%]',*CASES],[[n,*[ci(r[c]['diff'][k]) for c in CASES]]
 for n,k in [('Rank over First · novel','RankFirst'),('Rank over Sum · novel','RankSum'),
 ('Rank over Direct · novel','RankDirectNovel'),('Rank over Mean · lifetime','RankMean'),
 ('Overlap over Rank · novel','real'),('Overlap over Rank · echo','echo'),('Rank real over silence','RankGenuine'),
 ('Rank silence over echo','RankEchoCost'),('Across rank over Old rank','RankTransfer')]])
spread=[]
for c in CASES:
    for label,d in [('Rank · new',stat(c,'novel')),('Rank less First',r[c]['diff']['RankFirst']),
                    ('Across · later new',stat(c,'after',11)),('Across less Old',r[c]['diff']['RankTransfer'])]:
        spread.append([c,label,pct(d[4]),pct(d[3])+' to '+pct(d[5]),str(d[6])+'/20'])
spreads=table(['World','Comparison','Median','Middle half','Positive seeds'],spread)
transfer=table(['Later new groups · % saved [95%]',*CASES],[row(METHODS[i],'after',i) for i in [1,9,11,0,8,10]])
probe=table(['Novel sets',*['Springs '+k for k in PROBES],*['Traffic '+k for k in PROBES]],
  [[METHODS[j],*[pct(stat(c,k,j)[0]) for c in CASES for k in ['novel','Silence','Echo']]] for j in range(6)])


def samples(a,b):
    parts=components(a,0)
    y,l,d,_=parts
    w,foreign=a['weights'][0],b['weights'][0]
    p=np.stack([forecasts(parts,w,foreign,j) for j in range(3)])
    novel,pair,_=masks(a,0)
    novel[:,:32]=False
    u,t=np.where(novel)
    z=np.argmin(t)
    i,j=np.where(novel&pair)
    selected=[(u[z],t[z],0),(i[0],j[0],0)]
    def extreme(gain):
        a,q=np.unravel_index(np.argmax(gain[u,t]),(len(t),121))
        return (u[a],t[a],q)
    err=(p[...,1]-y)**2
    effect=(p[0,...,3]-y)**2-err[0]
    selected.extend([extreme(effect),extreme(-effect),extreme(err[2]-err[1]),extreme(err[1]-err[0])])
    result=[]
    data=inputs(a)[0]
    for i,t,q in selected:
        peers=a['links'][0,i,t].tolist()
        result.append(dict(u=int(i),t=int(t),q=int(q),peers=peers,newPair=bool(pair[i,t]),
            x=data[t,q:q+4].T[[i,*peers]].tolist(),y=float(y[i,t,q]),pred=p[:,i,t,q].tolist(),
            d=d[i,t,q].tolist(),base=float(l[i,t,q]),rank=w[i,t,6:].tolist()))
    return result


if __name__=='__main__':
    payload=dict(names=METHODS,records={c:{str(seed):samples(load(seed,c),load(seed,CASES[1-j])) for seed in SEEDS} for j,c in enumerate(CASES)})
    render(BASE,bars(False),payload,transferplot=bars(True),phases=phases,gaps=gaps,ordinary=ordinary,
           probe=probe,transfer=transfer,spreads=spreads)
