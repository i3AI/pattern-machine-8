const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/103/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,103)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'103.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('graph',id('chart'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
let events=0,scored=0,forecasts=0
for(let i=0;i<36;i++){
 const n=[16,48,80][i%3],a=data.s[i]
 id('size').value=i%3;id('world').value=Math.floor(i/3)
 for(let m=0;m<6;m++)for(let t=0;t<4;t++){
  id('model').value=m;id('time').value=t;w.draw()
  assert.deepEqual([...doc.querySelectorAll('.fire')].map(r=>[+r.dataset.i,+r.dataset.t]),a.raster[t][m].flatMap((row,j)=>row.map(k=>[j,k])))
  events++
 }
 for(const [q,b] of Object.values(data.z[n].windows).entries()){
  id('window').value=q;w.compare()
  for(let j=0;j<7;j++){
   const row=id('values').rows[j]
   assert.equal(row.cells[1].textContent,b.loss.mean[j].toFixed(5))
   assert.equal(row.cells[5].textContent,b.loss.diff[j].values[Math.floor(i/3)].toFixed(5))
  }
  scored++
 }
 for(let q=0;q<35;q++)for(let j=0;j<3;j++){
  id('visit').value=Math.floor(q/7);id('tick').value=q%7;id('who').value=j;w.replay()
  for(let m=0;m<7;m++){
   const row=id('samples').rows[m]
   assert.deepEqual([...row.cells].slice(1,4).map(v=>v.textContent),[a.x[q][j],a.p[m][q][j],a.y[q][j]].map(v=>v.toFixed(5)))
   forecasts++
  }
 }
}
console.log('103 cards, links, schedules, comparisons and forecasts',events,scored,forecasts)
