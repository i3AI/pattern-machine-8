const el=k=>document.getElementById(k),sel=k=>el(k).selectedIndex,
  data=JSON.parse(el('records').textContent),fmt=x=>x.toFixed(4);
for(const [k,vals] of [['world',Array.from({length:12},(_,i)=>i)],['visit',data.visits]]){
 for(const v of vals) el(k).add(new Option(v))
}
function current(){return data.runs[2*sel('world')+sel('size')]}
function update(){
 const r=current(),j=sel('visit'),s=sel('sample'),a=s<5?5*j+s:25+4*j+s-5,c=sel('site'),y=r.y[a][c]
 el('reading').textContent='Tick '+r.t[a]+' · reading '+fmt(r.x[a][c])+' · next target '+fmt(y)
 el('samples').innerHTML=data.names.map((name,m)=>{
   const p=r.p[m][a][c], cut=l=>a>=25&&m<6-l?fmt(r.cutp[m][l][a-25][c]):'—'
   return '<tr><th scope="row">'+name+'</th><td>'+fmt(p)+'</td><td>'+fmt((p-y)**2)+'</td><td>'+cut(0)+'</td><td>'+cut(1)+'</td></tr>'
 }).join('')
}
function chart(){
 const r=current(),m=sel('method')+1,t=Number(el('tick').value)
 const lines=[r.pred[m][0],...r.actual[m]],lo=Math.min(...lines.flat()),hi=Math.max(...lines.flat()),span=hi-lo||1
 const x=i=>90+640*i/63,y=v=>25+160*(hi-v)/span
 const label='World '+sel('world')+' · '+el('size').value+' sites · middle tick '+(64+t)+' · forecast '+fmt(lines[0][t])+' · A '+fmt(lines[1][t])+' · B '+fmt(lines[2][t])
 el('pairread').textContent=label
 el('signal').innerHTML='<svg viewBox="0 0 760 230" role="img"><title>'+label+'</title><g font-size="14" fill="#51666a">'+[0,.5,1].map(f=>'<text x="2" y="'+(30+160*f)+'">'+fmt(hi-f*span)+'</text><path stroke="#d4dedd" d="M90 '+(25+160*f)+'h640"/>').join('')+
 '<text x="90" y="212">64</text><text x="375" y="212">Middle tick</text><text x="710" y="212">127</text></g><path stroke="#829490" d="M'+x(t)+' 20v172"/>'+
 lines.map((v,i)=>'<polyline fill="none" stroke="'+['#006e6a','#b84425','#4256a0'][i]+'" stroke-width="2.3" stroke-dasharray="'+['none','9 5','3 4'][i]+'" points="'+v.map((z,k)=>x(k)+','+y(z)).join(' ')+'"/>').join('')+'</svg>'
}
for(const k of ['size','world','visit','site','sample'])el(k).addEventListener('change',update)
for(const k of ['size','world','method'])el(k).addEventListener('change',chart)
el('tick').addEventListener('input',chart)
update();chart()
