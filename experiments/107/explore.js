const id=k=>document.getElementById(k), ix=k=>id(k).selectedIndex;
const data=JSON.parse(id('records').textContent), f=x=>Number(x).toFixed(3)
const rows=a=>a.map(r=>'<tr><th>'+r[0]+'</th>'+r.slice(1).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')
const sign=x=>x>0?'+1':'−1'
for(let k=0;k<12;k++)id('world').add(new Option(k,k))
for(let j=0;j<20;j++)id('moment').add(new Option(['First','Text','Long','Ink','Return'][j>>2]+' · '+data.runs[0].t[j],j))
function draw(){
 const run=data.runs[2*ix('world')+ix('size')]
 const t=run.trials[ix('visit')][ix('sample')], l=ix('layout'), g=ix('goal')? -1:1
 const [x,y,c,a,p]=t.lab, tick=t.b-(ix('visit')===1?10:6)
 id('info').textContent='Section '+t.r+' · tick '+tick+' · x = '+sign(x)+', y = '+sign(y)+', cue = '+sign(c)+' selects '+(c>0?'x':'y')+'. At tick '+t.b+' the listener reads '+sign(t.cur)+' and predicts '+(t.b+1)+'. The actual next sign is '+sign(a)+'.'
 id('actions').innerHTML=rows(t.v[l].map((v,m)=>{
  const [h,j]=t.sl[l][m].map(Number), tie=Math.abs(h)===Math.abs(j)
  const chosen=Math.abs(h)>Math.abs(j)?0:1, u=g*Math.sign(chosen?j:h)
  const noise=a*(c>0?x:y), z=noise*(c>0?(chosen?x:u):(chosen?u:y))
  return [data.names[m],f(v),sign(a),f((v-a)**2),f(h),f(j),tie?'fair tie':(chosen?'y':'x')+' = '+sign(u),tie?((noise*(c>0?x:y)===g?50:0)+(h===0?25:(noise*Math.sign(c>0?h:j)>0?50:0)))+'%':sign(z)+(z===g?' ✓':' ×')]
 }))
 const b=ix('moment'),s=ix('site')
 id('reading').textContent=id('size').value+' sites · world '+ix('world')+' · tick '+run.t[b]+' → '+(run.t[b]+1)
 id('samples').innerHTML=rows(run.p.map((v,m)=>[data.names[m],f(run.x[m][b][s]),f(v[b][s]),f(run.y[m][b][s]),f((v[b][s]-run.y[m][b][s])**2)]))
}
document.querySelectorAll('select').forEach(x=>x.addEventListener('change',draw))
draw()
