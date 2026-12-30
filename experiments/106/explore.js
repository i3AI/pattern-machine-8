const id=k=>document.getElementById(k), ix=k=>id(k).selectedIndex;
const data=JSON.parse(id('records').textContent), f=x=>x.toFixed(4)
const rows=a=>a.map(r=>'<tr><th>'+r[0]+'</th>'+r.slice(1).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')
for(let k=0;k<12;k++)id('world').add(new Option(k,k))
id('world').selectedIndex=1
function draw(){
 const run=data.runs[2*ix('world')+ix('size')]
 const t=run.trials[6*ix('visit')+3*ix('dist')+ix('sample')],k=2*ix('signs')
 const [x,y,c,a,p]=t.lab
 const exp=[.8*p*(k&2?1:-1),.8*p*(k&4?1:-1)]
 id('info').textContent='Forecast tick '+t.b+' · section '+t.r+' · d/w = '+t.d+'/'+t.w+' · observed (x, y, cue) = ('+[x,y,c].join(', ')+') → '+a+'. Expected target for selected sources with negative / positive cue = '+exp.join(' / ')+'.'
 id('actions').innerHTML=rows(t.y.map((y,m)=>{
  const v=id('reset').checked&&(m===0||m===5)?t.reset[m===0?0:1]:y
  let u=0,w=0
  v.forEach((z,j)=>{u+=z*(j&4?1:-1)*(j&1?1:-1)/8;w+=z*(j&2?1:-1)*(j&1?1:-1)/8})
  return [data.names[m],f(v[k]),f(v[k+1]),f(v[k+1]-v[k]),f(.8*p*(u-w)-u*u-w*w)]
 }))
 const pos=Math.max(0,ix('moment'))
 id('moment').replaceChildren(...run.t.map((b,j)=>new Option(['First','Text','Middle','Ink','Return'][Math.floor(j/9)]+' · '+b,j)))
 id('moment').selectedIndex=pos
 const s=ix('site'),z=run.y[pos][s]
 id('reading').textContent=id('size').value+' sites · world '+ix('world')+' · tick '+run.t[pos]+' → '+(run.t[pos]+1)
 id('samples').innerHTML=rows(run.p.map((v,m)=>[data.names[m],f(run.x[pos][s]),f(v[pos][s]),f(z),f((v[pos][s]-z)**2)]))
}
document.querySelectorAll('input,select').forEach(x=>x.addEventListener('change',draw))
draw()
