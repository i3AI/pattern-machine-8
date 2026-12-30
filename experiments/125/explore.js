const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names.slice(0,12))id('model').add(new Option(name))
id('size').selectedIndex=2;id('visit').selectedIndex=6;id('tick').selectedIndex=4
let last="",shown=""
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=5*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const curves=r.curve[sel('visit')],series=[0,1,2,m].filter((v,k,a)=>a.indexOf(v)===k)
 const L=curves[0].length,H=Math.max(1.2,Math.ceil(5*Math.max(...series.flatMap(j=>curves[j])))/5)
 const color=j=>({0:'#b84425',1:'#006e6a',2:'#5942a0'}[j]||'#415366')
 const X=i=>60+600*(i+.5)/L,Y=v=>216-174*v/H
 const key=[sel('world'),sel('size'),sel('visit'),m].join('/')
 if(last!==key){
 last=key
 id('dynamic').innerHTML=[0,H/2,H].map(v=>'<path d="M60 '+Y(v)+'H660" stroke="#bfcac9"/><text x="54" y="'+(Y(v)+5)+'" text-anchor="end">'+v.toFixed(2)+'</text>').join('')+
 series.map((j,b)=>'<text x="'+(60+147*b)+'" y="21" fill="'+color(j)+'">'+data.names[j]+'</text><polyline stroke-width="2.5" fill="none" stroke="'+color(j)+'" points="'+curves[j].map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>'+curves[j].slice(L-1).map((v,i)=>'<circle cx="'+X(L-1)+'" cy="'+Y(v)+'" r="2.5" fill="'+color(j)+'"><title>'+data.names[j]+' · '+L+' · '+fmt(v)+'</title></circle>').join('')).join('')+
 '<text x="60" y="240">Start</text><text x="660" y="240" text-anchor="end">'+L+' intervals</text>'
 id('desc').textContent='Sensory'+' mean squared error per 512 origins. Last interval · '+series.map(j=>data.names[j]+' '+fmt(curves[j].at(-1))).join(' · ')
 }
 const index=[sel('world'),sel('size'),k,s].join('/')
 if(index===shown)return
 shown=index
 const terms=r.terms[k][s],j=Math.floor(s/4),e=r.evidence[k],peer=e.peer[j],g=e.gain[j]
 const score=b=>g*e.coef[b][j][0]-g*g*e.coef[b][j][1]
 const name=i=>sel('visit')%2?'spatial':data.domains[r.kind[i]]
 id('offer').textContent='Block starting at '+e.block*32+' · lane '+j+' ('+name(j)+') received lane '+peer+' ('+name(peer)+')'
 id('strength').textContent=fmt(g)
 id('fit').textContent=fmt(score(0))
 id('next').textContent=fmt(score(1))
 id('accept').style.width=(200*g)+'%'
 let subtotal=0
 id('steps').innerHTML=terms.map((v,j)=>{
   subtotal+=v
   const name=j===0?'Bottom':j===terms.length-1?'Top':'Level '+j
   return '<tr><th scope="row">'+name+'</th><td>'+fmt(v)+'</td><td>'+fmt(subtotal)+'</td><td>'+fmt((subtotal-r.y[k][s])**2)+'</td></tr>'
 }).join('')
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · input '+fmt(r.x[k][s])+' · next reading '+fmt(r.y[k][s])
 id('samples').innerHTML=data.names.map((name,j)=>{
   const p=r.p[j][k][s]
   return '<tr><th scope="row">'+name+'</th><td>'+fmt(p)+'</td><td>'+fmt((p-r.y[k][s])**2)+'</td></tr>'
 }).join('')
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
