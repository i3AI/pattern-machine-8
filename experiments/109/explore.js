const el=k=>document.getElementById(k),sel=k=>el(k).selectedIndex,
 data=JSON.parse(el('records').textContent),fmt=x=>x.toFixed(4)
for(let i=0;i<12;i++)el('world').add(new Option(i))
for(const v of ['First','Text','Long before','Long opening','Long later','Ink','Return'])
 for(const t of ['start','tick 63','tick 64','end − 2'])el('sample').add(new Option(v+' · '+t))
for(const v of ['Opening','Long late','Return late'])
 for(const t of ['most help','least help'])el('sample').add(new Option(v+' · '+t))
el('sample').selectedIndex=29
function update(){
 const r=data.runs[2*sel('world')+sel('size')],a=sel('sample'),c=sel('site'),y=r.y[a][c]
 el('reading').textContent='Tick '+r.t[a]+' · reading '+fmt(r.x[a][c])+' · next target '+fmt(y)
 el('estimates').innerHTML=data.names.slice(0,4).map((name,m)=>'<tr><th scope="row">'+name+'</th>'+['past','predicted','actual'].map(k=>'<td>'+r[k][m].toFixed(2)+'</td>').join('')+'</tr>').join('')
 el('samples').innerHTML=data.names.map((name,m)=>{
  const p=r.p[m][a][c],mute=a<28||m===5?'—':fmt(r.muted[m][a-28][c])
  return '<tr><th scope="row">'+name+'</th><td>'+fmt(p)+'</td><td>'+fmt((p-y)**2)+'</td><td>'+mute+'</td></tr>'
 }).join('')
}
for(const k of ['size','world','site','sample'])el(k).addEventListener('change',update)
update()
