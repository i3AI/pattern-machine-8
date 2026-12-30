const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names.slice(0,8))id('model').add(new Option(name))
for(let j=0;j<8;j++)id('sensor').add(new Option(j))
id('size').selectedIndex=2;id('visit').selectedIndex=4;id('tick').selectedIndex=4;id('sensor').selectedIndex=3;id('model').selectedIndex=1
let last="",shown=""
function draw(){
 const r=data.runs[3*sel('world')+sel('size')],k=6*sel('visit')+sel('tick'),m=sel('model'),s=sel('sensor')
 const curves=r.curve[sel('visit')],series=[0,1,2,m].filter((v,k,a)=>a.indexOf(v)===k)
 const L=curves[0].length,H=Math.max(.0001,...series.flatMap(j=>curves[j].map(Math.abs)))*1.08
 const color=j=>({0:'#b84425',1:'#006e6a',2:'#5942a0'}[j]||'#415366')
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
 const label=[1,4,7].includes(v)?['early input','early response','delayed input','delayed response'][r.reg[v][s]]:data.visits[v]
 id('reading').textContent='Tick '+r.t[k]+' · sensor '+s+' · '+label+' · target '+fmt(a[s][2])
 const active=[4,7].includes(v)
 id('actual').textContent=active?'Causal input for this site’s next responses · '+(k%6===5?'visit ends':b+r.wire[k][b+1]):'Inspect the first pair at this site · sensors '+b+' and '+(b+1)
 id('samples').innerHTML=data.names.map((name,j)=>{
    const site=r.samples[j][k].slice(b,b+4),x=site[s-b]
    const cols=[row(site.map(y=>y[0])),fmt(x[1]),fmt(x[5]*x[6]),fmt(x[4]),fmt((x[4]-x[2])**2),x[3]?'yes':'no',row(site.slice(0,2).map(y=>y[7])),b+site[1][3]]
    return '<tr'+(j===m?' style="background:#e3f2ed"':'')+'><th scope="row">'+name+'</th>'+cols.map(z=>'<td>'+z+'</td>').join('')+'</tr>'
 }).join('')
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
