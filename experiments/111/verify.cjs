const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/111/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,111)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'111.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const sign=x=>x>0?'+1':'−1',fmt=x=>x.toFixed(5)
const cells=(id0,m)=>Array.from(id(id0).children[m].children,x=>x.textContent)
const select=(k,v)=>{id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}
let count=0,live=0
for(let i=0;i<24;i++){
 select('world',i>>1);select('size',i%2)
 const r=data.runs[i],result=x=>sign(x)+(x===r.goal?' hit':' miss')
 for(let j=0;j<3;j++)for(let a=0;a<3;a++){
  select('period',j);select('block',a)
  const v=r.traces[j][a]
  const rects=id('trace').querySelectorAll('rect')
  assert.equal(rects.length,321)
  for(let t=0;t<64;t++){
   assert.equal(+rects[t].getAttribute('height'),50*Math.min(1,v.strength[0][t]))
   for(let m=0;m<4;m++)assert.equal(rects[65+64*m+t].getAttribute('fill'),v.flags[m][t]?'#b84425':'#e2e8e3')
  }
  for(const t of [0,18,63]){
   id('tick').value=t;id('tick').dispatchEvent(new w.Event('input'))
   assert(id('timing').textContent.startsWith('Block '+v.block+' · tick '+t+' · Graded strength '+fmt(Math.min(1,v.strength[0][t]))))
   assert(id('timing').textContent.endsWith(v.flags[0][t]?'reversed':'kept'))
  }
 }
 for(let j=0;j<6;j++){
  select('visit',j)
  for(let b=0;b<5;b++){
   select('sample',b)
   const z=r.cases[j][b]
   assert(id('reading').textContent.includes('Tick '+z.t+' · x '+sign(z.x[0])+' · y '+sign(z.x[1])+' · cue '+sign(z.x[2])))
   assert(id('reading').textContent.endsWith('target at t + 7 '+sign(z.target)))
   for(let m=0;m<6;m++){
    assert.deepEqual(cells('samples',m),[data.names[m],fmt(z.forecast[m]),(z.addr[m]?'y ':'x ')+sign(z.z[m]),result(z.answer[m]),fmt(z.slope[m]),sign(z.cue[m]),result(z.response[m])])
    count++
   }
  }
  for(let t=0;t<4;t++)for(let c=0;c<3;c++){
   select('time',t);select('sensor',c)
   const a=j*4+t
   for(let m=0;m<6;m++){
    assert.deepEqual(cells('live',m),[data.names[m],String(r.t[a]),...['x','p','y'].map(k=>fmt(r[k][m][a][c]))]);live++
   }
  }
 }
}
console.log({count,live})
