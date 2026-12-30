from score import *
def make():
    out={}
    for d in (4,8):
        for task in ('Together','Staggered'):
            by=[]
            for j in (0,2,4):
                rows=[]
                for k in range(12):
                    o=int((task=='Together')^(j==2))
                    a=load(4*k+2*(d==8)+o)
                    sl=slice(CUT[j+1]-32,CUT[j+1])
                    mse=a['loss'][:,sl,0].sum(1)/2047
                    sign=a['wrong'][:,sl,0].sum(1)/2047
                    v=dict(mse=mse,sign=sign,vsGate=mse[6]-mse,vsLinear=mse[7]-mse,vsRect=mse[2]-mse)
                    if task=='Together':
                        coef=a['table'].reshape(9,1+o,2,128,8)[:,int(j==4),1]@terms*a['pol'][0]/8
                        strength=(coef[:,:,0]-coef[:,:,1])/2
                        v.update(strength=strength.mean(1),benefit=(1.6*strength-(coef**2).sum(2)).mean(1))
                    rows.append(v)
                by.append({key:np.stack([r[key] for r in rows]) for key in rows[0]})
            for j,item in enumerate([*by,{key:by[2][key]-by[0][key] for key in by[0]}]):
                out[f'{d}-{task}-{j}']={key:list(map(stat,val.T)) for key,val in item.items()}
    (BASE/'visits.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
    return out
if __name__=='__main__':
    for k,v in make().items():
        print(k,' '.join('%s %.4f [%.4f,%.4f]'%(key,s[0]['mean'],s[0]['lo'],s[0]['hi']) for key,s in v.items() if key in ['mse','strength','benefit','vsRect']),[round(v['mse'][m]['mean'],4) for m in (2,6,7)])
