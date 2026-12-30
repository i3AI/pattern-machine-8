const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/102/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,102)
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
const data=JSON.parse(id('data').textContent)
assert(id('label').textContent.includes('7600'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'102.svg'),svg.outerHTML)
 }}
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
let profiles=0,examples=0,tables=0
for(const d of [16,48]){
 id('span').value=d;id('range').value=d
 for(const opt of id('window').options){
   id('window').value=opt.value;fire('window')
   const v=data.z[d+'-'+opt.textContent]
   for(let i=0;i<9;i++){
    const cells=id('stats').rows[i].cells
    assert.equal(cells[1].textContent,v.mse[i].toFixed(5))
    assert.equal(cells[3].textContent,(v.sign[i]*100).toFixed(1)+'%')
   }
   tables++
 }
 for(let k=0;k<12;k++){
   id('seed').value=k
   let u=data.s[k*2+(d===48)]
   fire('seed')
   assert.equal(id('offer').options.length,u.cases.length)
   for(let b=0;b<u.cases.length;b++){
      id('offer').value=b
      for(let q=0;q<6;q++){
       id('tick').value=q;report.window.diagram()
       const v=u.probes[b][q]
       for(let j=0;j<4;j++){
          const row=id('branch').rows[j]
          assert.equal(row.cells[1].textContent,v[j+2].toFixed(5))
          assert.equal(row.cells[2].textContent,((v[j+2]-v[1])**2).toFixed(5))
       }
       profiles++
      }
      const c=u.curve[b],diff=j=>c[j].map((x,i)=>x-c[j+1][i]),one=diff(0),two=diff(2)
      const limit=Math.max(.00001,...one.map(Math.abs),...two.map(Math.abs))
      assert.equal(id('graph').querySelectorAll('polyline').length,2)
      id('graph').querySelectorAll('polyline').forEach((line,j)=>{
       const actual=line.getAttribute('points').split(' ').map(p=>+p.split(',')[1])
       assert.deepEqual(actual,(j?two:one).map(x=>129-94*x/limit))
      })
   }
   for(let t=0;t<35;t++)for(let j=0;j<3;j++){
    id('sample').value=t;id('site').value=j;report.window.replay()
    assert(id('label').textContent.includes('Origin '+u.t[t]+' ·'))
    for(let m=0;m<9;m++){
      const c=id('rows').rows[m].cells,p=u.p[t][j][m]
      assert.equal(c[1].textContent,u.x[t][j].toFixed(3));assert.equal(c[2].textContent,p.toFixed(4))
      assert.equal(c[3].textContent,u.y[t][j].toFixed(3));assert.equal(c[4].textContent,((p-u.y[t][j])**2).toFixed(4))
    }
    examples++
   }
 }
}
if(process.argv[2])fs.writeFileSync(path.join(process.argv[2],'graph102.svg'),id('graph').querySelector('svg').outerHTML)
console.log('102 cards and links, drawings, windows, replay states',profiles,tables,examples)
