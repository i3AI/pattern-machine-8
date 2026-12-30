const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names.slice(0,8))id('model').add(new Option(name))
for(let j=0;j<8;j++)id('sensor').add(new Option(j))
id('size').selectedIndex=2;id('visit').selectedIndex=12;id('tick').selectedIndex=4;id('sensor').selectedIndex=3;id('model').selectedIndex=4
let last="",shown=""
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=5*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const curves=r.curve[sel('visit')],series=[0,2,3,m].filter((v,k,a)=>a.indexOf(v)===k)
 const L=curves[0].length,H=Math.max(.0001,...series.flatMap(j=>curves[j].map(Math.abs)))*1.08
 const color=j=>({0:'#b84425',2:'#006e6a',3:'#5942a0'}[j]||'#415366')
 const X=i=>60+600*(i+.5)/L,Y=v=>130-83*v/H
 const key=[sel('world'),sel('size'),sel('visit'),m].join('/')
 if(last!==key){
 last=key
 id('dynamic').innerHTML=[-H,0,H].map(v=>'<path d="M60 '+Y(v)+'H660" stroke="#bfcac9"/><text font-size="13" x="56" y="'+(Y(v)+5)+'" text-anchor="end">'+v.toFixed(4)+'</text>').join('')+
 series.map((j,b)=>'<text x="'+(60+147*b)+'" y="21" fill="'+color(j)+'">'+data.names[j]+'</text><polyline stroke-width="2.5" fill="none" stroke="'+color(j)+'" points="'+curves[j].map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>'+curves[j].slice(L-1).map((v,i)=>'<circle cx="'+X(L-1)+'" cy="'+Y(v)+'" r="2.5" fill="'+color(j)+'"><title>'+data.names[j]+' · '+L+' · '+fmt(v)+'</title></circle>').join('')).join('')+
 '<text x="60" y="240">Start</text><text x="660" y="240" text-anchor="end">'+L+' intervals</text>'
 id('desc').textContent='Savings in prior MSE · last interval · '+series.map(j=>data.names[j]+' '+fmt(curves[j].at(-1))).join(' · ')
 }
 const index=[sel('world'),sel('size'),k,s,m].join('/')
 if(index===shown)return
 shown=index
 const v=sel('visit'),a=r.samples[0][k],b=s-s%4,row=x=>x.map(fmt).join('  ')
 const label=[2,5,6,7,12,13].includes(v)?(v>=12?(r.reg[v][s]>=4?'long · ':'short · '):'')+['early driver','early response','late driver','late response'][r.reg[v][s]%4]:data.visits[v]
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · '+label+' · '+(a[s][3]?'inspected':'hidden')
 id('actual').textContent='Completed input '+row(a.slice(b,b+4).map(x=>x[0]))+' · target '+fmt(a[s][2])
 id('samples').innerHTML=data.names.map((name,j)=>{
    const x=r.samples[j][k][s]
    return '<tr'+(j===m?' style="background:#e3f2ed"':'')+'><th scope="row">'+name+'</th>'+[row(x.slice(7,11)),fmt(x[5]),fmt(x[5]*x[6]),fmt(x[4]),fmt((x[4]-x[2])**2)].map(z=>'<td>'+z+'</td>').join('')+'</tr>'
 }).join('')
 const [first,lanes]=r.timeline[k]
 if(id('raster').dataset.key!==first+'-'+index.split('/').slice(0,3).join('/')){
   id('raster').dataset.key=first+'-'+index.split('/').slice(0,3).join('/')
   const X=t=>141+500*(t-first)/255
   id('raster').innerHTML=lanes.map((line,j)=>{
      const y=22+j*30
      return '<text x="12" y="'+(y+5)+'">'+['Site 0','Site 1','Population','Regular'][j]+'</text><path d="M140 '+y+'H642" stroke="#cad5d1"/>'+line.map(([t,z])=>'<path class="stamp" stroke="'+(z===2?'#ba4b1b':j===2?'#58469f':'#006e6a')+'" stroke-width="3" d="M'+X(t)+' '+(y-8)+'v16"><title>Tick '+t+'</title></path>').join('')
   }).join('')+'<path d="M'+X(r.t[k])+' 5V129" stroke="#162934" stroke-dasharray="3 3"/><text x="140" y="150">'+first+'</text><text x="641" y="150" text-anchor="end">'+(first+255)+'</text>'
 }
 id('rule').textContent='Population steps in this window · '+lanes[2].length+' · regular steps · '+lanes[3].length
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
