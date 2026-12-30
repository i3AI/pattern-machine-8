from audit import tab,extra,eq,NAMES,np,BASE
idx=np.random.default_rng(873).choice(16,(20000,16))
weights=np.stack([(idx==i).mean(1) for i in range(16)],1)
def check(x,stored):
    m=weights@x
    eq([sum(x)/len(x),*np.quantile(m,(.025,.975)),sum(x>0),np.median(x),min(x),87300+np.argmin(x)],stored)
for k,r in tab.items():
    gap=[]
    for cond in ('Ordered','Shuffled'):
        for w,item in r[cond].items():
            if w=='curve':continue
            for key,x in item['raw'].items():eq(np.mean(x,axis=0),item['means'][key])
            x=np.array(item['raw']['mse'])
            y=100-100*x/x[:,9,None]
            eq(y,item['raw']['saving'])
            # Count strict wins on the checked records, avoiding 1e-14 cancellation on identical losses.
            y=np.asarray(item["raw"]["saving"])
            for name,v in item['stats'].items():
                j=NAMES.index(name)
                check(y[:,j],v)
                if j:check(y[:,0]-y[:,j],item['vs'][name])
            check(y[:,11]-y[:,5],item['transfer'])
            if w=='Life':gap.append(y[:,0]-y[:,5])
            if cond=='Ordered':
                if w=='Life':
                    for name in NAMES[1:6]+['Dense']:assert item['vs'][name][1]>0
                    for name in ['Full','Given']:assert item['stats'][name][1]>0
                if w.endswith('Late'):assert item['vs']['Random'][1]>0
                if w in ('Life','SwapLate','ReturnLate'):assert item['transfer'][1]>0
                if w=='ReturnLate':
                    assert item['stats']['Old'][1]>0 and y[:,10].mean()>=.5*y[:,0].mean()
    check(gap[0]-gap[1],r['continuity']);assert r['continuity'][1]>0
    for name,item in extra[k].items():
        m=np.array(item['raw'])
        for j,x in enumerate(m.T):
            check(x,item['stats'][j])
            if j<3:check(m[:,3]-x,item['drop'][j])
    o=r['Ordered'];t=o['Life']; useful=o['Useful']['means'];m=t['means']
    print(k,'savings, gap over Random, transfer, old')
    for x in [t['stats']['Value'],t['vs']['Random'],t['transfer'],o['ReturnLate']['stats']['Old']]:
        print(np.array(x[:6]).round(3),x[6])
    print('useful kept, hit, wrong among all, useful fraction')
    print(np.round(useful['kept'],2),np.round(useful['hit'],2),np.round(m['false'],2),useful['count']/6144)
    print('Shuffled Value minus Random',np.round(r['Shuffled']['Life']['vs']['Random'][:3],3))
    print('Swap, Return early',o['SwapEarly']['means']['saving'][0],o['ReturnEarly']['means']['saving'][0])
assert len(list((BASE/'withdraw').glob('*.npz')))==64
print('All comparisons checked')
