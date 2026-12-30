from score import *
def main():
    Z=json.loads((BASE/'summary.json').read_text())
    rows={}
    for n in WIDTHS:
        obj={}
        for name in ['Pooled Late','Pooled Changed','Pooled Stable','Pooled Early','Returning Ink','Returning Bits','Lifetime']:
            z=Z[str(n)][name]
            loss={k:np.array([v['values'] for v in z[k]]) for k in ['prior','hidden','local']}
            row={}
            for k,m in loss.items():
                a=m-m[5]
                low,hi=np.percentile(a[:,draws].mean(2),[2.5,97.5],axis=1)
                row[k]=[dict(mean=x.mean(),lo=l,hi=h,wins=int((x>0).sum()),worst=x.min()) for x,l,h in zip(a,low,hi)]
            obj[name]=row
        rows[n]=obj
    (BASE/'direct.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
    for n,r in rows.items():
        for w in ['Pooled Late','Pooled Changed','Returning Ink','Returning Bits']:
            print(n,w,[(NAMES[m],*[round(r[w]['prior'][m][k],6) for k in ['mean','lo','hi']],r[w]['prior'][m]['wins']) for m in ([1,4,8] if w.startswith('Pooled') else [1])])
if __name__=='__main__':main()
