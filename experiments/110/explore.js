const el=k=>document.getElementById(k),sel=k=>el(k).selectedIndex,
 data=JSON.parse(el('records').textContent),fmt=x=>x.toFixed(5),sign=x=>x>0?'+1':'−1'
for(let i=0;i<12;i++)el('world').add(new Option(i))
for(const v of data.visits)el('visit').add(new Option(v))
el('visit').selectedIndex=1
const table=(key,rows)=>el(key).innerHTML=rows.map(([name,...cells])=>'<tr><th scope="row">'+name+'</th>'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')
function update(){
 const r=data.runs[2*sel('world')+sel('size')],j=sel('visit'),s=sel('sample'),v=r.cases[j][s]
 el('reading').textContent=(s===4&&!v.fail?'No Fixed failure here. Showing largest error. ':'')+
 'Tick '+v.t+' · x '+sign(v.x[0])+' · y '+sign(v.x[1])+' · cue '+sign(v.x[2])+' · polarity '+sign(r.pi)+' · goal '+sign(r.goal)+
 ' · listener at t + 6 '+sign(v.reading)+' · target at t + 7 '+sign(v.target)
 const result=x=>sign(x)+(x===r.goal?' hit':' miss')
 table('samples',data.names.map((name,m)=>[name,fmt(v.forecast[m]),(v.addr[m]?'y ':'x ')+sign(v.z[m]),result(v.answer[m]),fmt(v.slope[m]),sign(v.cue[m]),result(v.response[m])]))
 const a=4*j+sel('time'),c=sel('sensor')
 table('live',data.names.map((name,m)=>[name,r.t[a],...['x','p','y'].map(k=>fmt(r[k][m][a][c]))]))
}
for(const k of ['size','world','visit','sample','sensor','time'])el(k).addEventListener('change',update)
update()
