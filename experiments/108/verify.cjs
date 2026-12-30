const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/108/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,108)
const card=index.querySelector('.entry')
assert.equal(card.getAttribute('href'),base+'report.html')
assert.equal(card.querySelector('img').getAttribute('src'),base+'plots/thumb.svg')
for(const [a,b] of [['h3','h1'],['.verdict','.verdict'],['p','.lead'],['.kicker','.kicker']])
 assert.equal(card.querySelector(a).textContent,doc.querySelector(b).textContent)
assert(card.querySelector('.verdict.not'))
assert.equal(doc.querySelector('header a').getAttribute('href'),'../../index.html#experiments')
for(const [d,dir] of [[index,'.'],[doc,base]]){
 const ids=[...d.querySelectorAll('[id]')].map(el=>el.id)
 assert.equal(new Set(ids).size,ids.length)
 for(const el of d.querySelectorAll('[href],[src]')){
  const url=el.getAttribute('href')||el.getAttribute('src')
  if(url.startsWith('https:'))continue
  const [p,frag]=url.split('#')
  if(p)assert(fs.existsSync(path.join(dir,p)),p)
  if(frag)assert((!p?d:path.basename(p)==='index.html'?index:new JSDOM(read(path.join(dir,p))).window.document).getElementById(frag),url)
 }
}
const data=JSON.parse(id('records').textContent)
if(process.argv[2]){
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'108.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
let samples=0,pairs=0
function choose(k,v){
 if(k==='tick')id(k).value=v
 else id(k).selectedIndex=v
 id(k).dispatchEvent(new w.Event(k==='tick'?'input':'change'))
}
const f=v=>v.toFixed(4)
for(let i=0;i<24;i++){
 choose('world',Math.floor(i/2));choose('size',i%2)
 const r=data.runs[i]
 for(let j=0;j<5;j++){
  choose('visit',j)
  for(let c=0;c<3;c++){
   choose('site',c)
   for(let s=0;s<9;s++){
    choose('sample',s)
    const a=s<5?5*j+s:25+4*j+s-5
    const y=r.y[a][c]
    assert.equal(id('reading').textContent,'Tick '+r.t[a]+' · reading '+f(r.x[a][c])+' · next target '+f(y))
    for(let m=0;m<8;m++){
     const p=r.p[m][a][c],cells=Array.from(id('samples').children[m].children,td=>td.textContent)
     const cut=l=>a<25||m>=6-l?'—':f(r.cutp[m][l][a-25][c])
     assert.deepEqual(cells,[data.names[m],f(p),f((p-y)**2),cut(0),cut(1)])
     samples++
    }
   }
  }
 }
 for(let m=1;m<4;m++){
  choose('method',m-1)
  const series=[r.pred[m][0],...r.actual[m]],hi=Math.max(...series.flat()),lo=Math.min(...series.flat())
  for(let t=0;t<64;t++){
   choose('tick',t)
   const text=id('pairread').textContent
   assert(text.endsWith('middle tick '+(t+64)+' · forecast '+f(series[0][t])+' · A '+f(series[1][t])+' · B '+f(series[2][t])))
   const lines=id('signal').querySelectorAll('polyline')
   assert.equal(lines.length,3)
   for(let u=0;u<3;u++){
    const [x,y]=lines[u].getAttribute('points').split(' ')[t].split(',').map(Number)
    assert(Math.abs(x-(90+640*t/63))<1e-9)
    assert(Math.abs(y-(25+160*(hi-series[u][t])/(hi-lo||1)))<1e-9)
   }
   pairs++
  }
 }
}
console.log({samples,pairs})
