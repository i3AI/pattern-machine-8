const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names.slice(0,8))id('model').add(new Option(name))
id('size').selectedIndex=2;id('tick').selectedIndex=4
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=5*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const a=r.levels[m][k],total=a.reduce((v,w)=>v+w,0)
 id('bar').innerHTML=a.map((v,i)=>'<span style="width:'+100*v/total+'%;background:'+['#056b66','#32948b','#84bbb3','#6779a3','#5a4d81','#40728f','#ad5123'][i===a.length-1?6:i]+'"></span>').join('')
 id('ledger').textContent=a.map((v,i)=>(i===a.length-1?'Root':'Level '+(i+1))+' '+fmt(v)).join(' · ')
 id('label').textContent=data.names[m]+' · block '+Math.floor(r.t[k]/32)+' · total '+fmt(total)
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · input '+fmt(r.x[k][s])+' · next reading '+fmt(r.y[k][s])
 id('samples').innerHTML=data.names.map((name,j)=>{
   const p=r.p[j][k][s],q=j<8?fmt(r.q[j][k][s]):'—'
   return '<tr><th scope="row">'+name+'</th><td>'+fmt(p)+'</td><td>'+fmt((p-r.y[k][s])**2)+'</td><td>'+q+'</td></tr>'
 }).join('')
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
