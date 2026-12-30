const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/100/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,100)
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
assert(id('label').textContent.includes('4767'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'100.svg'),svg.outerHTML)
 }}
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
let profiles=0,examples=0,tables=0
for(const d of [4,8]){
 id('distance').value=d;id('range').value=d
 for(let k=0;k<12;k++)for(let j=0;j<3;j++)for(let t=0;t<16;t++)for(let m=0;m<9;m++){
  id('world').value=k;id('which').value=j;id('method').value=m;id('moment').value=t%8;id('stage').value=t>>3
  report.window.choice()
  const u=data.s[k*4+2*(d===8)+(j!==1)],r=t+(j===2?16:0)
  assert(id('fact').textContent.includes('Origin '+u.u[r]+' ·'))
  const p=u.answer[r][m]
  for(let i=0;i<8;i++){
   let a=id('truth').rows[i]
   assert.equal(a.cells[4].textContent,p[i].toFixed(4));assert.equal(a.cells[5].textContent,(p[i]-p[i^1]).toFixed(4))
   const real=u.source[r].every((v,j)=>(v===1)===Boolean(i&(4>>j)))
   assert.equal(a.cells[6].textContent,real?String(u.target[r]):'—')
  }
  profiles++
 }
 for(const tag of Array.from(id('case').options,r=>r.value))for(const w of ['first','early','late','all','practice']){
    id('case').value=tag;id('window').value=w;fire('window')
    const v=data.z[d+'-'+tag][w]||data.z[d+'-'+tag].all
    for(let i=0;i<9;i++)assert.equal(id('stats').rows[i].cells[1].textContent,v.mse[i].toFixed(5))
    tables++
 }
}
for(let i=0;i<48;i++){
 const u=data.s[i],o=i%2
 id('seed').value=Math.floor(i/4);id('order').value=o;id('span').value=i%4<2?4:8
 for(let t=0;t<40;t++)for(let j=0;j<3;j++){
   id('sample').value=t;id('site').value=j;report.window.replay()
   assert(id('label').textContent.includes('origin '+u.t[t]+' ·'))
   for(let m=0;m<9;m++){
    const c=id('rows').rows[m].cells,p=u.p[t][j][m]
    assert.equal(c[1].textContent,u.x[t][j].toFixed(3));assert.equal(c[2].textContent,p.toFixed(4))
    assert.equal(c[3].textContent,u.y[t][j].toFixed(3));assert.equal(c[4].textContent,((p-u.y[t][j])**2).toFixed(4))
   }
   examples++
 }
}
console.log('100 cards and links, profiles, windows, replay states',profiles,tables,examples)
