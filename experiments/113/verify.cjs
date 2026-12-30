const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/113/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,113)
const card=index.querySelector('.entry')
assert.equal(card.getAttribute('href'),base+'report.html')
assert.equal(card.querySelector('img').getAttribute('src'),base+'plots/thumb.svg')
for(const [a,b] of [['h3','h1'],['.verdict','.verdict'],['p','.lead'],['.kicker','.kicker']])
 assert.equal(card.querySelector(a).textContent,doc.querySelector(b).textContent)
assert(card.querySelector('.verdict.partly'))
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'113.svg'),svg.outerHTML)
 save('duration',doc.querySelector('#evidence .scroll svg'));save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const select=(k,v)=>{if(id(k).selectedIndex!==v){id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}}
let maps=0,forecasts=0
const fmt=x=>x.toFixed(5)
for(let i=0;i<24;i++){
 select('world',i>>1);select('size',i%2)
 const n=i%2?64:16
 for(let j=0;j<5;j++)for(let h=0;h<3;h++){
  select('visit',j);select('point',h)
  const a=data.runs[i][j][h]
  for(let m=0;m<10;m++){
   select('model',m)
   const o=a.order[m]
   assert.equal(id('map').children.length,n)
   let correct=0
   for(let v=0;v<n;v++){
    const e=id('map').children[v],good=(o[(v+1)%n]+n-o[v])%n===(j===2?n-1:1)
    correct+=good
    assert.equal(+e.textContent,o[v])
    assert.equal(e.className,j%2?'':good?'good':'other')
   }
   assert(id('caption').textContent.startsWith(data.names[m]+' · meeting '+a.t+' · '))
   if(j%2===0)assert(id('caption').textContent.includes(' · '+correct+' of '+n+' correct'))
   maps++
  }
  for(let t=0;t<4;t++)for(let s=0;s<4;s++){
   select('tick',t);select('sensor',s)
   assert.equal(id('reading').textContent,'Tick '+(a.t*512+[0,63,64,510][t])+' · sensor '+s+' · input '+fmt(a.x[t][s])+' · next reading '+fmt(a.y[t][s]))
   for(let m=0;m<10;m++){
    let p=a.pred[m][t][s]
    assert.deepEqual(Array.from(id('samples').children[m].children,e=>e.textContent),[data.names[m],String(a.order[m].indexOf(s)),fmt(p),fmt((p-a.y[t][s])**2),fmt(a.loss[m]),String(a.move[m])])
    forecasts++
   }
  }
 }
}
console.log({maps,forecasts})
