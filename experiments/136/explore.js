const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names)id('model').add(new Option(name))
for(let j=0;j<8;j++)id('sensor').add(new Option(j))
id('size').selectedIndex=2;id('visit').selectedIndex=11;id('tick').selectedIndex=4;id('sensor').selectedIndex=3;id('model').selectedIndex=5
let ax="",last="",shown=""
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=6*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const metric=sel('metric'),curves=r.curve[sel('visit')][metric],series=[0,3,4,m].filter((v,k,a)=>a.indexOf(v)===k)
 const L=curves[0].length,H=Math.max(.0001,...series.flatMap(j=>curves[j].map(Math.abs)))*1.08
 const color=j=>({0:'#b84425',3:'#006e6a',4:'#5942a0'}[j]||'#415366')
 const X=i=>77+583*(i+.5)/L,Y=v=>metric===2?215-170*v/H:130-83*v/H
 const key=[sel('world'),sel('size'),sel('visit'),m,metric].join('/')
 if(last!==key){
 last=key
 id('dynamic').innerHTML=(metric===2?[0,H/2,H]:[-H,0,H]).map(v=>'<path d="M60 '+Y(v)+'H660" stroke="#bfcac9"/><text font-size="13" x="74" y="'+(Y(v)+5)+'" text-anchor="end">'+v.toPrecision(3)+'</text>').join('')+
 series.map((j,b)=>'<text x="'+(60+147*b)+'" y="21" fill="'+color(j)+'">'+data.names[j]+'</text><polyline stroke-width="2.5" fill="none" stroke="'+color(j)+'" points="'+curves[j].map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>'+curves[j].slice(L-1).map((v,i)=>'<circle cx="'+X(L-1)+'" cy="'+Y(v)+'" r="2.5" fill="'+color(j)+'"><title>'+data.names[j]+' · '+L+' · '+fmt(v)+'</title></circle>').join('')).join('')+
 '<text x="60" y="240">Start</text><text x="660" y="240" text-anchor="end">'+L+' intervals</text>'
 id('desc').textContent=['Sensor savings × 10⁶','Local savings × 10⁶','Gain at limit (%)'][metric]+' · last interval · '+series.map(j=>data.names[j]+' '+fmt(curves[j].at(-1))).join(' · ')
 }
 const axisKey=[sel('world'),sel('size'),sel('side')].join('/')
 if(ax!==axisKey){
   ax=axisKey
   const d=r.axis,xx=i=>56+i*31,yy=v=>214-170*v
   const points=d.axis.map(w=>w.map(v=>v[sel('side')]))
   const marks=['Peer','Own','Fixed'],colors=['#b84425','#006e6a','#5942a0']
   id('alignment').innerHTML='<rect x="'+(d.lead[0]?164.5:412.5)+'" y="44" width="248" height="170" fill="#d3e6df"/>'+
     [0,.5,1].map(v=>'<path d="M46 '+yy(v)+'H670" stroke="#92aaa5"/><text x="35" y="'+(yy(v)+5)+'" text-anchor="end">'+v+'</text>').join('')+
     marks.map((m,j)=>'<text fill="'+colors[j]+'" x="'+(55+j*120)+'" y="25">'+m+'</text><polyline stroke="'+colors[j]+'" fill="none" stroke-width="2.3" points="'+points.map((p,i)=>xx(i)+','+yy(p[j])).join(' ')+'"/>').join('')+
     ['Earlier','Link','Invert'].map((name,k)=>'<text x="'+[100,289,536][k]+'" y="240" text-anchor="middle">'+name+'</text>').join('')
   id('alignmentText').textContent='Shaded visit with advance evidence · '+(d.lead[0]?'Link':'Invert')+' · last release · '+marks.map((m,j)=>m+' '+fmt(points.at(-1)[j])).join(' · ')
 }
 const index=[sel('world'),sel('size'),k,s,m].join('/')
 if(index===shown)return
 shown=index
 const v=sel('visit'),a=r.samples[0][k],b=s-s%4,row=x=>x.map(fmt).join('  ')
 const label=[1,4,7,11,12].includes(v)?['early input','early response','delayed input','delayed response'][r.reg[k][s]%4]:data.visits[v]
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · '+label+' · target '+fmt(a[s][2])
 id('actual').textContent='Site input '+row(a.slice(b,b+4).map(x=>x[0]))+' · '+(a[s][3]?'inspected':'hidden')+(v>=11&&r.reg[k][s]>=4?' · relationship changed':'')
 id('samples').innerHTML=data.names.map((name,j)=>{
    const x=r.samples[j][k][s]
    const cols=[row(x.slice(7,11)),fmt(x[11]),fmt(x[1]),fmt(x[5]),fmt(x[5]*x[6]),fmt(x[4]),fmt((x[4]-x[2])**2)]
    return '<tr'+(j===m?' style="background:#e3f2ed"':'')+'><th scope="row">'+name+'</th>'+cols.map(z=>'<td>'+z+'</td>').join('')+'</tr>'
 }).join('')
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
