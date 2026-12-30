const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/109/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,109)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'109.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
let samples=0
const f=v=>v.toFixed(4)
for(let i=0;i<24;i++){
 id('size').selectedIndex=i%2;id('world').selectedIndex=i>>1
 const r=data.runs[i]
 id('world').dispatchEvent(new w.Event('change'))
 for(let m=0;m<4;m++){
  assert.deepEqual(Array.from(id('estimates').children[m].children,t=>t.textContent),[data.names[m],...['past','predicted','actual'].map(k=>r[k][m].toFixed(2))])
 }
 for(let c=0;c<3;c++){
  id('site').selectedIndex=c
  for(let a=0;a<34;a++){
   id('sample').selectedIndex=a
   id('sample').dispatchEvent(new w.Event('change'))
   const y=r.y[a][c]
   assert.equal(id('reading').textContent,'Tick '+r.t[a]+' · reading '+f(r.x[a][c])+' · next target '+f(y))
   for(let m=0;m<7;m++){
    const p=r.p[m][a][c]
    assert.deepEqual(Array.from(id('samples').children[m].children,t=>t.textContent),[data.names[m],f(p),f((p-y)**2),a<28||m===5?'—':f(r.muted[m][a-28][c])])
    samples++
   }
  }
 }
}
console.log({samples})
