const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/101/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,101)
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
assert(id('label').textContent.includes('12077'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'101.svg'),svg.outerHTML)
 }}
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
let profiles=0,examples=0,tables=0
for(const d of [16,48]){
 id('span').value=d;id('range').value=d
 for(const opt of id('window').options){
   id('window').value=opt.value;fire('window')
   const v=data.z[d+'-'+opt.textContent]
   for(let i=0;i<11;i++){
    const cells=id('stats').rows[i].cells
    assert.equal(cells[1].textContent,v.mse[i].toFixed(5))
    assert.equal(cells[3].textContent,(v.sign[i]*100).toFixed(1)+'%')
   }
   tables++
 }
 for(let k=0;k<12;k++){
   id('seed').value=k
   let u=data.s[k*2+(d===48)]
   for(let b=0;b<18;b++)for(let m=0;m<10;m++){
    id('moment').value=b;id('method').value=m;report.window.diagram()
    assert(id('details').textContent.includes('Block '+(u.blocks[b]+1)+' ·'))
    const texts=Array.from(id('graph').querySelectorAll('text'),a=>a.textContent).slice(5)
    const route=u.routes[b][m],truth=u.routes[b][8]
    const expected=[]
    for(let j=0;j<d/2;j+=2)if(j!==2){
      let v=route[j],t=truth[j]
      expected.push(String(2*(Math.abs(v)-1)),String(2*j+1),String(2*j+2),String(2*(t-1)),Math.abs(v)===t?'Yes':'No',v<0?'−':'+')
    }
    assert.deepEqual(texts,expected);profiles++
   }
   for(let t=0;t<35;t++)for(let j=0;j<3;j++){
    id('sample').value=t;id('site').value=j;report.window.replay()
    assert(id('label').textContent.includes('Origin '+u.t[t]+' ·'))
    for(let m=0;m<11;m++){
      const c=id('rows').rows[m].cells,p=u.p[t][j][m]
      assert.equal(c[1].textContent,u.x[t][j].toFixed(3));assert.equal(c[2].textContent,p.toFixed(4))
      assert.equal(c[3].textContent,u.y[t][j].toFixed(3));assert.equal(c[4].textContent,((p-u.y[t][j])**2).toFixed(4))
    }
    examples++
   }
 }
}
if(process.argv[2])fs.writeFileSync(path.join(process.argv[2],'graph101.svg'),id('graph').querySelector('svg').outerHTML)
console.log('101 cards and links, drawings, windows, replay states',profiles,tables,examples)
