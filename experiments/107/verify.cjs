const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/107/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,107)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'107.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
let views=0,live=0
const close=(x,y)=>assert(Math.abs(+x-y)<.000501,x+' != '+y)
const sign=x=>x>0?'+1':'−1'
for(const [i,a] of data.runs.entries()){
 id('size').selectedIndex=i%2;id('world').selectedIndex=i>>1
 for(let j=0;j<3;j++)for(const [q,t] of a.trials[j].entries())for(let l=0;l<2;l++)for(let g of [-1,1]){
  for(const [key,pos] of Object.entries({visit:j,sample:q,layout:l,goal:g<0?1:0}))id(key).selectedIndex=pos
  id('goal').dispatchEvent(new w.Event('change'))
  assert(id('info').textContent.includes('At tick '+t.b+' the listener reads '+sign(t.cur)))
  const [x,y,c,v]=t.lab
  for(let m=0;m<8;m++){
   const row=id('actions').rows[m].cells
   assert.equal(row[0].textContent,data.names[m])
   close(row[1].textContent,t.v[l][m]);assert.equal(row[2].textContent,sign(v))
   close(row[3].textContent,(t.v[l][m]-v)**2)
   const r=t.sl[l][m].map(Number)
   close(row[4].textContent,r[0]);close(row[5].textContent,r[1])
   const natural=[x,y],which=c>0?0:1,flip=v*natural[which]
   let win=0
   for(const tie of [0,1])for(const coin of [-1,1]){
    const pick=Math.abs(r[0])===Math.abs(r[1])?tie:(Math.abs(r[1])>Math.abs(r[0])?1:0)
    const input=natural.slice()
    input[pick]=r[pick]===0?coin:g*Math.sign(r[pick])
    const result=flip*input[which]
    if(result===g)win+=25
    if(Math.abs(r[0])!==Math.abs(r[1])){
      assert.equal(row[6].textContent,'xy'[pick]+' = '+sign(input[pick]))
      assert.equal(row[7].textContent,sign(result)+(result===g?' ✓':' ×'))
    }
   }
   if(Math.abs(r[0])===Math.abs(r[1]))assert.equal(row[7].textContent,win+'%')
  }
  views++
 }
 for(let t=0;t<20;t++)for(let j=0;j<3;j++){
  id('site').selectedIndex=j;id('moment').selectedIndex=t;w.draw()
  assert(id('reading').textContent.includes('tick '+a.t[t]+' →'))
  for(let m=0;m<2;m++){
   const r=id('samples').rows[m].cells
   close(r[1].textContent,a.x[m][t][j]);close(r[2].textContent,a.p[m][t][j]);close(r[3].textContent,a.y[m][t][j])
   close(r[4].textContent,(a.y[m][t][j]-a.p[m][t][j])**2)
   live++
  }
 }
}
console.log('107 cards and links, views and live forecasts',views,live)
