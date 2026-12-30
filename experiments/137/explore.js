const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names)id('model').add(new Option(name))
for(let j=0;j<8;j++)id('sensor').add(new Option(j))
id('size').selectedIndex=2;id('visit').selectedIndex=11;id('tick').selectedIndex=4;id('sensor').selectedIndex=3;id('model').selectedIndex=5
let last="",shown=""
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=6*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const metric=sel('metric'),curves=r.curve[sel('visit')][metric],series=[0,3,6,m].filter((v,k,a)=>a.indexOf(v)===k)
 const L=curves[0].length,H=Math.max(.0001,...series.flatMap(j=>curves[j].map(Math.abs)))*1.08
 const color=j=>({0:'#b84425',3:'#006e6a',6:'#5942a0'}[j]||'#415366')
 const X=i=>77+583*(i+.5)/L,Y=v=>metric===2?215-170*v/H:130-83*v/H
 const key=[sel('world'),sel('size'),sel('visit'),m,metric].join('/')
 if(last!==key){
 last=key
 id('dynamic').innerHTML=(metric===2?[0,H/2,H]:[-H,0,H]).map(v=>'<path d="M60 '+Y(v)+'H660" stroke="#bfcac9"/><text font-size="13" x="74" y="'+(Y(v)+5)+'" text-anchor="end">'+v.toPrecision(3)+'</text>').join('')+
 series.map((j,b)=>'<text x="'+(60+147*b)+'" y="21" fill="'+color(j)+'">'+data.names[j]+'</text><polyline stroke-width="2.5" fill="none" stroke="'+color(j)+'" points="'+curves[j].map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>'+curves[j].slice(L-1).map((v,i)=>'<circle cx="'+X(L-1)+'" cy="'+Y(v)+'" r="2.5" fill="'+color(j)+'"><title>'+data.names[j]+' · '+L+' · '+fmt(v)+'</title></circle>').join('')).join('')+
 '<text x="60" y="240">Start</text><text x="660" y="240" text-anchor="end">'+L+' intervals</text>'
 id('desc').textContent=['Prior savings × 10⁶','Hidden savings × 10⁶'][metric]+' · last interval · '+series.map(j=>data.names[j]+' '+fmt(curves[j].at(-1))).join(' · ')
 }
 const index=[sel('world'),sel('size'),k,s,m].join('/')
 if(index===shown)return
 shown=index
 const v=sel('visit'),a=r.samples[m][k],b=s-s%4,row=x=>x.map(fmt).join('  ')
 const label=[1,4,7,11,12].includes(v)?['early input','early response','delayed input','delayed response'][r.reg[k][s]%4]:data.visits[v]
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · '+label+' · target '+fmt(a[s][2])
 id('actual').textContent=data.names[m]+' input '+row(a.slice(b,b+4).map(x=>x[0]))+' · '+(a[s][3]?'inspected':'hidden')+(v>=11&&r.reg[k][s]>=4?' · relationship changed':'')
 id('samples').innerHTML=data.names.map((name,j)=>{
    const x=r.samples[j][k][s]
    const cols=[row(r.samples[j][k].slice(b,b+4).map(w=>w[0])),x[3]?'seen':'hidden',fmt(x[11]),row(x.slice(7,11)),fmt(x[1]),fmt(x[5]),fmt(x[5]*x[6]),fmt(x[4]),fmt((x[4]-x[2])**2)]
    return '<tr'+(j===m?' style="background:#e3f2ed"':'')+'><th scope="row">'+name+'</th>'+cols.map(z=>'<td>'+z+'</td>').join('')+'</tr>'
 }).join('')
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
