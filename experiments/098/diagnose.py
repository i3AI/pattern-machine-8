from score import *
def explore():
    output=[];groups=[];forecasts=[];dates=[]
    for i in range(48):
        k,o=divmod(i,2)
        v=load(i);f=read(i);y=target(i)[0]
        wh=f['whole'].T
        d=v['dates']
        gate=d[f['choice'][-1,0,[11,14]]]
        groups.append([int((gate!=576).all()),int(all(order(o)[t//192]==ctx for t,ctx in zip(gate,['10','01']) if t<576) and (gate!=576).all())])
        dates.append(gate.tolist())
        def reg(a):
            X=np.column_stack([np.ones(len(y)),a])
            return X[HOLD]@np.linalg.lstsq(X[:512],y[:512],rcond=None)[0]
        idx=[np.where(d//192==j)[0][-1] for j in range(4)]
        single=((wh[:512]-y[:512,None])**2).mean(0).argmin()
        p=np.stack([f['p'][0,HOLD],reg(wh),reg(wh[:,idx]),wh[HOLD,single],f['p'][-1,HOLD]])
        output.append(((p-y[HOLD])**2).mean(1))
    m=np.array(output)
    a=field(m);a.update(groups=groups,dates=dates,loss=m.tolist())
    a['regVsSingle']=stat(m[:,3]-m[:,1])
    a['latestVsAll']=stat(m[:,2]-m[:,1])
    return a
if __name__=='__main__':
    z=explore()
    (BASE/'mixture.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    print(z['mse'])
    for u in z['diff']+[z['latestVsAll']]:
        print(u['mean'],u['lo'],u['hi'],u['wins'],u['orders'])
    for j in np.array(z['groups']).T:
        print(j.sum(),np.array(z['loss'])[j==1].mean(0),np.array(z['loss'])[j==0].mean(0))
