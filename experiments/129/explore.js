const id=k=>document.getElementById(k),sel=k=>id(k).selectedIndex,data=JSON.parse(id('records').textContent),fmt=x=>x.toFixed(5)
for(let j=0;j<12;j++)id('world').add(new Option(j))
for(const name of data.visits)id('visit').add(new Option(name))
for(const name of data.names.slice(0,8))id('model').add(new Option(name))
id('size').selectedIndex=2;id('visit').selectedIndex=3;id('tick').selectedIndex=4;id('sensor').selectedIndex=3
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
 id('desc').textContent=(sel('visit')%2 && sel('visit')<7?'Target':'All-sensor')+' prior MSE per 512 origins. Last interval · '+series.map(j=>data.names[j]+' '+fmt(curves[j].at(-1))).join(' · ')
 }
 const index=[sel('world'),sel('size'),k,s].join('/')
 if(index===shown)return
 shown=index
 const v=sel('visit'),j=2*s, coin=r.coin[k][s]
 const fmtPair=a=>a.slice(j,j+2).map(fmt).join(' / ')
 const group=v===7?'cue':v%2?(s<2?'source '+s+' · useful side '+(r.wire[v][j]?'left':'right'):'target '+(s-2)):data.domains[r.kind[Math.floor(s/2)]]
 id('reading').textContent='Tick '+r.t[k]+' · '+group+' · sensors '+r.ids[j]+' and '+r.ids[j+1]
 id('actual').textContent='Actual readings '+fmtPair(r.y[k])+' · shared draw '+fmt(coin)
 id('samples').innerHTML=data.names.map((name,a)=>{
    const [x,p,bid,seen]=r.samples[a][k],q=seen[j]?j+1:j
    const loss=(p[q]-r.y[k][q])**2
    return '<tr><th scope="row">'+name+'</th>'+[fmtPair(x),fmtPair(p),fmtPair(bid),v===3&&s===3?fmt(r.received[a][k]):"—",seen[j]?'Left':'Right',fmt(loss)].map(x=>'<td>'+x+'</td>').join('')+'</tr>'
 }).join('')
 id('route').textContent=v===3&&s===3?'Across the tree · sensor '+r.remote+' supplied the driving sign one tick earlier, except at the visit boundary. The remote column shows each model’s completed input, including forecasts used for missing readings.':'Select Switch and Pair 3 to inspect the remote input.'
 const [x,p,bid,seen]=r.samples[0][k]
 const [slope,strength,delta,active]=r.credit[k]
 const value=strength
 id('risk').textContent='Previous innovation '+fmtPair(delta)+' · squared effect '+fmtPair(strength)
 id('credit').textContent='Credit '+fmtPair(value)+' · next bids '+fmtPair(bid.map((v,h)=>v+active[h]*(value[h]-v)/32))
 const h=seen[j]?j:j+1, q=seen[j]?j+1:j
 id('action').textContent='Revealed sensor '+r.ids[h]+' at '+fmt(r.y[k][h])+'. Kept the forecast '+fmt(p[q])+' at sensor '+r.ids[q]+'.'
 id('cost').textContent='Actual hidden loss '+fmt((p[q]-r.y[k][q])**2)+' · had it inspected the other sensor '+fmt((p[h]-r.y[k][h])**2)
}
for(const el of document.querySelectorAll('select'))el.onchange=draw
draw()
