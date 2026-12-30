const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names.slice(0,6))id('model').add(new Option(name))
id('size').selectedIndex=2;id('tick').selectedIndex=4
let last=""
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=5*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const curves=r.curve[sel('visit')],series=[0,1,5,m].filter((v,k,a)=>a.indexOf(v)===k)
 const L=curves[0].length,H=Math.max(1.2,Math.ceil(5*Math.max(...series.flatMap(j=>curves[j])))/5)
 const color=j=>({0:'#b84425',1:'#006e6a',5:'#5942a0'}[j]||'#415366')
 const X=i=>60+600*(i+.5)/L,Y=v=>216-174*v/H
 const key=[sel('world'),sel('size'),sel('visit'),m].join('/')
 if(last!==key){
 last=key
 id('dynamic').innerHTML=[0,H/2,H].map(v=>'<path d="M60 '+Y(v)+'H660" stroke="#bfcac9"/><text x="54" y="'+(Y(v)+5)+'" text-anchor="end">'+v.toFixed(2)+'</text>').join('')+
 series.map((j,b)=>'<text x="'+(60+147*b)+'" y="21" fill="'+color(j)+'">'+data.names[j]+'</text><polyline stroke-width="2.5" fill="none" stroke="'+color(j)+'" points="'+curves[j].map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>'+curves[j].slice(L-1).map((v,i)=>'<circle cx="'+X(L-1)+'" cy="'+Y(v)+'" r="2.5" fill="'+color(j)+'"><title>'+data.names[j]+' · '+L+' · '+fmt(v)+'</title></circle>').join('')).join('')+
 '<text x="60" y="240">Start</text><text x="660" y="240" text-anchor="end">'+L+' intervals</text>'
 id('desc').textContent=([0,2,4,7,8].includes(sel('visit'))?'Distant':'Sensory')+' mean squared error per 512 origins. Last interval · '+series.map(j=>data.names[j]+' '+fmt(curves[j].at(-1))).join(' · ')
 }
 const layout=r.layout[m][k]
 id('retention').textContent=layout?data.names[m]+' · '+layout.length+' sensors in learned order. A teal, B orange. The gap separates the top branches.':'Native order has no true group labels.'
 id('groups').innerHTML=[...layout].map((v,i)=>'<span style="flex:1;background:'+(v==='A'?'#006e6a':'#b84425')+';margin-left:'+(i===layout.length/2?'10px':'0')+'"></span>').join('')
 id('groups').setAttribute('aria-label',layout||'No group labels')
 const a=r.levels[m][k],total=a.reduce((v,w)=>v+w,0)
 id('bar').innerHTML=a.map((v,i)=>'<span style="width:'+100*v/total+'%;background:'+['#056b66','#32948b','#84bbb3','#6779a3','#5a4d81','#40728f','#ad5123'][i===a.length-1?6:i]+'"></span>').join('')
 id('ledger').textContent=a.map((v,i)=>(i===a.length-1?'Root':'Level '+(i+1))+' '+fmt(v)).join(' · ')
 id('label').textContent=data.names[m]+' · block '+Math.floor(r.t[k]/32)+' · total '+fmt(total)
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · input '+fmt(r.x[k][s])+' · next reading '+fmt(r.y[k][s])
 id('samples').innerHTML=data.names.map((name,j)=>{
   const p=r.p[j][k][s],q=j<6?fmt(r.q[j][k][s]):'—'
   return '<tr><th scope="row">'+name+'</th><td>'+fmt(p)+'</td><td>'+fmt((p-r.y[k][s])**2)+'</td><td>'+q+'</td></tr>'
 }).join('')
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
