from audit import *
z=json.loads((BASE/'summary.json').read_text());extras=json.loads((BASE/'extra.json').read_text())
sel=np.random.default_rng(874).choice(16,(20000,16))
weights=np.stack([(sel==v).mean(1) for v in range(16)],axis=1)
def check(x,entry):
    eq([x.mean(),*np.quantile(weights@x,[.025,.975]),sum(x>0),np.median(x),min(x),87400+x.argmin()],entry)
for k,r in z.items():
    for name,row in r.items():
        if name in ('effort','curve'):continue
        for key,x in row['raw'].items():eq(np.mean(x,axis=0),row['means'][key])
        y=np.array(row['raw']['saving'])
        for label,w in row['stats'].items():
            j=NAMES.index(label);check(y[:,j],w)
            if j:check(y[:,0]-y[:,j],row['vs'][label])
        if name=='Change':
            assert row['stats']['Known'][1]>0
            for m in ['Fresh','Raw','Commands','Late','Forward','Broken','First']:assert row['vs'][m][1]>0
        if name in ['Change','Life']:
            for m in ['Random','Count']:assert row['vs'][m][1]>0
            assert row['vs']['Gram'][2]<0
        if name in ['Life','ChangeEarly','ReturnEarly']:assert row['stats']['Round'][1]>0
        if name in ['Change','Return']:assert row['stats']['Old'][1]>0
    v=extras[k];data=np.asarray(v['raw']);eq(data.mean(0),v['means'])
    for j,m in enumerate(['Round','Gram','Project']):
        for l,label in enumerate(['base','rot']):
            check(data[:,0,j,l],v['stats'][label+m])
            if j:check(data[:,0,0,l]-data[:,0,j,l],v['stats'][label+'vs'+m])
    eq(data[:,0,0,0],np.asarray(r['Change']['raw']['saving'])[:,0])
    print(k,'Round vs First',r['Change']['stats']['Round'])
    print('broken vs first',r['Change']['stats']['Broken'])
    print('independent',np.round(r['Independent']['means']['saving'],3))
    print('Round vs Count',np.round(r['Change']['vs']['Count'][:3],4))
print('Checked all primary and exploratory comparisons')
