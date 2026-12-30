from score import *


def diagnose(items,condition):
    result={}
    for m in ['Own','Shared']:
        rows=[]
        subsets=[[],[]]
        for a in items:
            mask=a['truth'][S]<0
            k=condition+'_'+m+'_'
            bad=a[k+'sign'][:4]!=a['truth'][S:S+4]
            degree=np.bincount(a[k+'links'][0].ravel(),minlength=N)
            rows.append([bad[0,mask].mean(),bad[0,~mask].mean(),bad[:,mask].mean(),bad[:,~mask].mean()])
            for j in [0,1]:
                b=bad[0,mask&((degree>0)==j)]
                subsets[j].append([len(b),int((~b).sum())])
        result[m]=dict(values=rows,summary=describe_all(np.array(rows)),listenerCounts=subsets)
        print(condition,m,np.round(np.mean(rows,0),4),np.sum(subsets,1).tolist())
    return result


if __name__=='__main__':
    out={}
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        print(case)
        out[case]={c:diagnose(items,c) for c in ['Sensor','Both']}
    (BASE/'diagnostic.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
