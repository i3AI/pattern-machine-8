from audit import *
def make(s,k,d):
    r,a,x,z,receipt,beta,phi,weights=audit(s,k,d)
    t=np.arange(N);delay=r['delay'];paid=r['reward'][t,r['choice']]
    q=measures(r)
    due=np.zeros((M,N+8))
    np.add.at(due,(np.arange(M)[:,None],t+delay),receipt)
    # Keep all other receipts fixed, for every possible option.
    def options(u):
        state=r['level'][:,u,None]
        future=np.empty((M,8,8))
        for j in range(8):
            mass=due[:,u+j+1,None]
            if j+1==delay[u]:mass=mass+r['ctx'][u]*r['reward'][u]-receipt[:,u,None]
            state=(1.8*np.tanh((.92*state+.34*mass)/1.8) if r['tone'][u+j] else .84*state+.30*mass)+.08*r['noise'][u+j]
            future[:,:,j]=state
        return future[np.arange(M),:,r['horizon'][:,u]-1]
    novel=np.arange(3072,5120)
    # First use of a target and first example of each timing switch.
    v=q['gapError'][0,novel]
    place=novel[np.argmax(v)]
    typical=novel[np.argmin(abs(v-np.median(v)))]
    local=z['pred'][0].argmax(1)
    pick=r['choice'][0]
    # Compare the actual choice to the fast actor's preference on the same trajectory.
    diff=[]
    for u in novel:
        if local[u]==pick[u]:
            diff.append(0.);continue
        f=options(u)[0]
        score=r['reward'][u]-2*(f-r['goal'][u])**2
        diff.append(score[pick[u]]-score[local[u]])
    sample=[3072,novel[np.argmax(diff)],novel[np.argmin(diff)],typical,place,1536,3584,5120]
    rows=[]
    for u in sample:
        u=int(u);actual=options(u);j=pick[u];sl=slice(u-12,u+17)
        eq(actual[np.arange(M),r['choice'][:,u]],r['level'][np.arange(M),u+r['horizon'][:,u].astype(int)])
        eq(actual[np.arange(M),r['choice'][:,u]]-actual[np.arange(M),(r['choice'][:,u]+1)%8],q['gap'][:,u])
        fast=weights[0][u//64,:,:6]
        row=dict(t=u,delay=int(delay[u]),goal=r['goal'][u],ctx=int(r['ctx'][u]),law='Tone' if r['tone'][u] else 'Motion',
            level=r['level'][:,sl],targets=r['goal'][sl],arrive=due[:,sl],receipt=receipt[:,sl],offset=r['delay'][sl],
            port=r['port'][:,u],horizon=r['horizon'][:,u],choice=r['choice'][:,u],pay=r['reward'][u],
            pred=z['pred'][:,u],future=z['future'][:,u],actual=actual,terms=phi[:,u],fast=fast,
            beta=beta[:,u],reading=x[u],opts=a['opts'][u],cue=a['cue'][u],mem=r['mem'][u],
            mute=int(r['muted'][u]),forced=r['forced'][u],explore=bool(r['explore'][u]))
        rows.append(row)
    (BASE/'examples'/path(s,k,d).with_suffix('.json').name).write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
if __name__=='__main__':make(*job(int(sys.argv[1])))
