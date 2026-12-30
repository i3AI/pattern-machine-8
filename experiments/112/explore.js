const el=k=>document.getElementById(k),sel=k=>el(k).selectedIndex,
 data=JSON.parse(el('records').textContent),fmt=x=>x.toFixed(5),sign=x=>x>0?'+1':'−1'
for(let i=0;i<12;i++)el('world').add(new Option(i))
for(const v of data.visits)el('visit').add(new Option(v))
for(const v of data.names)el('model').add(new Option(v))
el('size').selectedIndex=1
el('point').selectedIndex=2
function state(){
 const j=sel('visit'),m=sel('model'),a=data.runs[2*sel('world')+sel('size')][j][sel('point')]
 return {j,m,a}
}
function examples(){
 const {a}=state(),b=sel('tick'),s=sel('sensor')
 el('reading').textContent='Tick '+(a.t*512+[0,63,64,510][b])+' · sensor '+s+' · input '+fmt(a.x[b][s])+' · next reading '+fmt(a.y[b][s])
 el('samples').innerHTML=data.names.map((name,k)=>'<tr><th scope="row">'+name+'</th>'+[a.order[k].indexOf(s),fmt(a.pred[k][b][s]),fmt((a.pred[k][b][s]-a.y[b][s])**2),fmt(a.loss[k]),a.move[k]].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')
}
function map(){
 const {j,m,a}=state(),o=a.order[m],n=o.length
 let count=0
 el('map').innerHTML=o.map((v,i)=>{
   const yes=(o[(i+1)%n]-v+n)%n===(j===2?n-1:1)
   if(yes)count++
   return '<span class="'+(j%2?'':yes?'good':'other')+'" title="Site '+i+' holds sensor '+v+'">'+v+'</span>'
 }).join('')
 el('caption').textContent=data.names[m]+' · meeting '+a.t+' · '+(j%2?'natural stream, no known order':count+' of '+n+' correct neighbors')+' · '+a.move[m]+' swaps at the end'
}
for(const k of ['world','size','visit','point','model','tick','sensor'])el(k).addEventListener('change',()=>{
 if(!['tick','sensor'].includes(k))map()
 if(k!=='model')examples()
})
map();examples()
