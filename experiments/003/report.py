from reports.notebook import bars,table,render
from score import load,summary
from run import BASE,CASES,MODELS
names=dict(stable='No event',private='One sensor turns',world='World turns',both='Both change',
           gain='One gain changes',common='All sensors turn')
models=['A alone','Average','Length rule','Peer check','True fault supplied']
data=load()
r=summary(data)
assert r['joint_passes']==7
thumb=bars('Correct attribution at tick 11',[(names[k],r[k]['accuracy'],color)
       for k,color in zip(['private','world','both','gain'],['#006e6a','#b84425','#b84425','#006e6a'])],percent=True)
classification=table(['Case','Local alarm','Length + time','Peers + time','Seeds passing'],
      [[names[k],f"{r[k]['local_alarm']:.1%}",f"{r[k]['length']:.1%}",f"{r[k]['accuracy']:.1%}",
        f"{r[k]['passes']} / 20"] for k in CASES[:-1]])
def forecast(period):
    return table(['Case']+models,[[names[k]]+[f"{r[k][period][m]:.3f}" for m in MODELS] for k in CASES])
for d in data.values():
    for trial in d['cases'].values():
        for v in trial:v.pop('trace')
render(BASE,thumb,dict(names=names,models=models,runs=data),classification=classification,
       early=forecast('early'),later=forecast('later'))
