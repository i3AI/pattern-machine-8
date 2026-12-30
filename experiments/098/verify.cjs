const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/098/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,98)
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
const data=JSON.parse(id('data').textContent)
assert(id('label').textContent.includes('37973'))
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['plot',id('plot').querySelector('svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'98.svg'),svg.outerHTML)
 }}



let plots=0,states=0,rows=0
for(const mode of [0,1]){
 id('mode').value=mode;fire('mode')
 const v=mode?data.z.live:data.z.curve
 for(let m=1;m<v.length;m++){
  id('method').value=m;fire('method')
  const a=[v[0],v[m]],hi=Math.max(...a.flat())*1.04
  assert.equal(id('plot').querySelectorAll('polyline').length,2)
  id('plot').querySelectorAll('polyline').forEach((p,j)=>{
    assert.deepEqual(p.getAttribute('points').split(' ').map(r=>+r.split(',')[1]),a[j].map(y=>186-y*158/hi))
  })
  plots++
 }
}
for(let tag of Array.from(id('case').options,v=>v.value)){
 id('case').value=tag;fire('case')
 const a=data.z[tag]
 assert.equal(id('stats').rows.length,a.mse.length)
 for(let i=0;i<a.mse.length;i++)assert.equal(id('stats').rows[i].cells[1].textContent,a.mse[i].toFixed(4))
}
for(let i=0;i<48;i++){
 const u=data.s[i]
 id('seed').value=Math.floor(i/2);id('order').value=i%2;fire('order')
 for(let j=1;j<=8;j++){
  id('block').value=j;id('block').dispatchEvent(new report.window.Event('input'))
  const d=u.dates[j-1]
  assert.deepEqual(Array.from(id('logic').querySelectorAll('strong'),x=>x.textContent),d.map(k=>[i%2?'01':'10',i%2?'10':'01','00','Entry'][Math.floor(k/192)]))
  assert.deepEqual(Array.from(id('logic').children,x=>+x.lastChild.textContent.split(' ')[1]),d)
  states++
 }
 for(let j=0;j<10;j++){
  id('sample').value=j;report.window.replay()
  assert(id('label').textContent.includes('Origin '+(36864+u.t[j])+' ·'))
  let [x,y,z,a,b]=u.inputs[j]
  assert(id('readings').textContent.includes((b<0?(a<0?x:y):z)*u.pol===u.target[j]?'no flip':'noise flipped'))
  const pred=u.pred[j].concat(u.live[j])
  for(let k=0;k<pred.length;k++){
   let v=id('rows').rows[k].cells
   assert.equal(v[1].textContent,String(u.x[j]))
   assert.equal(v[2].textContent,pred[k].toFixed(4))
   assert.equal(v[3].textContent,String(u.target[j]))
   assert.equal(v[4].textContent,((pred[k]-u.target[j])**2).toFixed(4))
   rows++
  }
 }
}
console.log('98 cards and links, 9 tables, plots, archive states, forecasts',plots,states,rows)
