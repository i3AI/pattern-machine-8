from score import *
def main():
    z=json.loads((BASE/'summary.json').read_text())
    obj={}
    for n,r in z.items():
        obj[n]={}
        for w in ['Pooled Late','Pooled Changed','Pooled Stable','Pooled Early','Link first Late','Invert first Late','Link end Late','Invert end Late','Lead end Late','Common end Late','Many end Late','Switch end Target','Returning Ink','Returning Bits','Risk end Response','Lifetime']:
            obj[n][w]={}
            for key in ['prior','hidden','middle']:
                x=np.array([q['values'] for q in r[w][key]])
                x-=x[3:4].copy()
                q=np.quantile(x[:,draws].mean(2),[.025,.975],axis=1)
                obj[n][w][key]=[dict(mean=v.mean(),lo=lo,hi=hi,wins=int((v>0).sum())) for v,lo,hi in zip(x,*q)]
                np.testing.assert_allclose(x.mean(1),[q['mean']-r[w][key][3]['mean'] for q in r[w][key]],atol=1e-11)
            if n=='128' or w=='Pooled Late':
                print(n,w,*(f"{v['mean']:.7f} [{v['lo']:.7f},{v['hi']:.7f}] {v['wins']}" for v in [obj[n][w]['prior'][1],obj[n][w]['prior'][2],obj[n][w]['prior'][4]]))
    (BASE/'own.json').write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
