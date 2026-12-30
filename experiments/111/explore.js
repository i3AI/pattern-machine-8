const el=k=>document.getElementById(k),sel=k=>el(k).selectedIndex,
 data=JSON.parse(el('records').textContent),fmt=x=>x.toFixed(5),sign=x=>x>0?'+1':'−1'
for(let i=0;i<12;i++)el('world').add(new Option(i))
for(const v of data.visits)el('visit').add(new Option(v))
el('visit').selectedIndex=1
const table=(key,rows)=>el(key).innerHTML=rows.map(([name,...cells])=>'<tr><th scope="row">'+name+'</th>'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')
function draw(){
 const r=data.runs[2*sel('world')+sel('size')],v=r.traces[sel('period')][sel('block')],t=Number(el('tick').value)
 const x=b=>102+10*b
 let svg='<svg viewBox="0 0 760 252" role="img"><title>Selected request strength and actual reversals in block '+v.block+'</title><g font-size="15" fill="#51666a"><text x="10" y="26">Strength</text><text x="75" y="55">1</text><text x="75" y="103">0</text>'
 for(let b=0;b<64;b++){
  const h=50*Math.min(1,v.strength[0][b])
  svg+='<rect width="8" height="'+h+'" x="'+x(b)+'" y="'+(100-h)+'" fill="#006e6a"/>'
 }
 svg+='<rect fill="none" stroke="#122e38" stroke-width="1.4" x="'+(x(t)-1)+'" y="36" width="10" height="183"/>'
 for(let m=0;m<4;m++){
  svg+='<text x="8" y="'+(131+m*27)+'">'+data.names[m]+'</text>'
  v.flags[m].forEach((b,j)=>{svg+='<rect width="8" height="15" x="'+x(j)+'" y="'+(119+27*m)+'" fill="'+(b?'#b84425':'#e2e8e3')+'"/>'})
 }
 el('trace').innerHTML=svg+'<text x="100" y="244">0</text><text x="385" y="244">Tick within block</text><text x="724" y="244">63</text></g></svg>'
 el('timing').textContent='Block '+v.block+' · tick '+t+' · Graded strength '+fmt(Math.min(v.strength[0][t],1))+' · reversal probability '+fmt((1-Math.min(1,v.strength[0][t]))/2)+' · '+(v.flags[0][t]?'reversed':'kept')
}
for(const k of ['size','world','period','block'])el(k).addEventListener('change',draw)
el('tick').addEventListener('input',draw)
draw()
function update(){
 const r=data.runs[2*sel('world')+sel('size')],j=sel('visit'),s=sel('sample'),v=r.cases[j][s]
 el('reading').textContent=(s===4&&!v.fail?'No Graded failure here. Showing largest error. ':'')+
 'Tick '+v.t+' · x '+sign(v.x[0])+' · y '+sign(v.x[1])+' · cue '+sign(v.x[2])+' · polarity '+sign(r.pi)+' · goal '+sign(r.goal)+
 ' · listener at t + 6 '+sign(v.reading)+' · target at t + 7 '+sign(v.target)
 const result=x=>sign(x)+(x===r.goal?' hit':' miss')
 table('samples',data.names.map((name,m)=>[name,fmt(v.forecast[m]),(v.addr[m]?'y ':'x ')+sign(v.z[m]),result(v.answer[m]),fmt(v.slope[m]),sign(v.cue[m]),result(v.response[m])]))
 const a=4*j+sel('time'),c=sel('sensor')
 table('live',data.names.map((name,m)=>[name,r.t[a],...['x','p','y'].map(k=>fmt(r[k][m][a][c]))]))
}
for(const k of ['size','world','visit','sample','sensor','time'])el(k).addEventListener('change',update)
update()
