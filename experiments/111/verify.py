from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==24
for i,r in enumerate(payload['runs']):
    k,n=cfg(i);a=load(i)
    def eq(x,y):np.testing.assert_allclose(x,y,atol=5.01e-7,rtol=0)
    for key in ('x','y','p'):eq(r[key],a[key])
    eq(r['t'],a['t'][0]);eq(r['goal'],goal(i)[0]);eq(r['pi'],polarity(i)[0])
    times=np.r_[512*64:1024*64-7,1088*64:1856*64-11,1920*64:2688*64-7]
    for visit in r['traces']:
        for z in visit:
            off=z['start']
            eq(times[off:off+64],z['block']*64+np.arange(64))
            eq(z['strength'],a['strength'][:4,off:off+64,0])
            eq(z['flags'],a['rev'][:4,off:off+64,0])
    for j,cases in enumerate(r['cases']):
        x,ties=common(i,j);e=16%n
        for z in cases:
            t=z['t'];idx=int(np.where(PROBES==t)[0][0]);u,v,c=x[t,[12,13,14]]
            eq(z['x'],[u,v,c]);assert u!=v
            eq(z['target'],x[t+7,e]);eq(z['reading'],x[t+6,e])
            eq(z['forecast'],a['listener'][:,j,t+6-64,0]);eq(z['slope'],a['cue'][:,j,idx,0])
            for m in range(6):
                g=r['goal'];outcome=x[t+7,e];d=a['cue'][m,j,idx,0]
                cmd=ties[idx,0,2] if d==0 else g*np.sign(d)
                eq(z['cue'][m],cmd);eq(z['response'][m],outcome if c==cmd else -outcome)
                s=a['source'][m,j,idx,0];add=ties[idx,0,0] if abs(s[0])==abs(s[1]) else np.argmax(abs(s))
                val=ties[idx,0,1] if s[add]==0 else g*np.sign(s[add])
                eq(z['addr'][m],add);eq(z['z'][m],val)
                actual=(u,v)[int(c<0)]
                eq(z['answer'][m],outcome if (add!=int(c<0) or val==actual) else -outcome)
print('Verified embedded cases, both interventions and live records')
