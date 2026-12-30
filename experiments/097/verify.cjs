const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/097/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,97)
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
assert(id('label').textContent.includes('29759'))
assert(id('desc').textContent.includes('Block 452'))


const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['plot',id('plot').querySelector('svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'97.svg'),svg.outerHTML)
 }}


let curves=0,rows=0,sw=0
for(const key of Array.from(id('case').options,v=>v.value))for(const w of ['first','early','late','all'])for(let m=0;m<8;m++){
 const v=data.z[key]
 id('case').value=key;id('window').value=w;id('method').value=m;fire('method')
 assert.equal(id('stats').rows[m].cells[1].textContent,v[w].mse[m].toFixed(5))
 assert.equal(id('stats').querySelector('.focus th').textContent,data.names[m])
 const arr=[7,0,m].map(i=>v.curve[i]),lo=Math.min(...arr.flat()),hi=Math.max(...arr.flat())
 assert.equal(id('plot').querySelectorAll('polyline').length,3)
 id('plot').querySelectorAll('polyline').forEach((p,i)=>{
  assert.deepEqual(p.getAttribute('points').split(' ').map(x=>+x.split(',')[1]),arr[i].map(y=>188-157*(y-lo)/(hi-lo||1)))
 })
 curves++
}
for(let i=0;i<24;i++){
 const a=data.s[i]
 id('seed').value=Math.floor(i/2);id('order').value=i%2;fire('order')
 for(let t=0;t<a.t.length;t++)for(let j=0;j<3;j++){
    id('visit').value=Math.floor(t/8);id('sample').value=t%8;id('site').value=j;report.window.replay()
    assert(id('label').textContent.includes('origin '+a.t[t]+' ·'))
    for(let m=0;m<8;m++){
     const x=id('rows').rows[m].cells,p=a.p[t][j][m]
     assert.equal(x[1].textContent,a.x[t][j].toFixed(3))
     assert.equal(x[2].textContent,p.toFixed(4))
     assert.equal(x[4].textContent,((p-a.y[t][j])**2).toFixed(4))
    }
    rows++
 }
 for(let k=0;k<a.changes.length;k++){
    const u=a.changes[k]
    id('change').value=k;report.window.showChange()
    assert(id('desc').textContent.includes('Block '+u.b+' ·'))
    assert.deepEqual(Array.from(id('logic').querySelectorAll('strong'),v=>v.textContent),u.date.map(v=>v<0?'Update':'← '+v))
    assert.deepEqual(Array.from(id('impact').rows,r=>r.cells[1].textContent),u.val.map(v=>v.toFixed(4)))
    sw++
 }
}
console.log('97 cards and links checked, plots, replay states, decisions',curves,rows,sw)
