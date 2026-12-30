from score import *
def trace(s,p,c):
    with np.load(BASE/'diagnostic'/path(s,p,c).name) as r:return r['trace']
def compare(p,c):
    a=np.stack([trace(s,p,c) for s in SEEDS])
    assert a.shape==(16,63,8,4,5)
    out={}
    for key,values in [('First',a[:,:,0,:,4]),('Rest',a[:,:,1:,:,4].mean(2)),('Total',a[:,:,:,:,4].mean(2)),
                       ('Effort',a[:,:,0,:,1]),('Contrast',a[:,:,0,:,2])]:
        v=values.mean(1)
        data=dict(Revised=v[:,0],Forced=v[:,1],Coin=v[:,2:].mean(1))
        data.update({k+'-Revised':data[k]-v[:,0] for k in ['Coin','Forced']})
        out[key]={name:dict(raw=scores.tolist(),stats=stat(scores)) for name,scores in data.items()}
    out['profile']=a.mean((0,1)).tolist()
    return out
if __name__=='__main__':
    assert len(list((BASE/'diagnostic').glob('*.npz')))==64
    data={}
    for p,c in JOBS:
        print(c,p)
        q=data[c+str(p)]=compare(p,c)
        for name,metric in list(q.items())[:-1]:
            print(name,*[round(x['stats'][0],5) for x in metric.values()],np.round(metric['Coin-Revised']['stats'][1:4],5))
    (BASE/'extra.json').write_text(json.dumps(data,allow_nan=False))
