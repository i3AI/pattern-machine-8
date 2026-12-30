const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/094/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,94)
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
  if(frag)assert((!p?d:path.basename(p)==='index.html'?index:doc).getElementById(frag),url)
 }
}
const data=JSON.parse(id('data').textContent)
assert(id('reading').textContent.includes('13549'))
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['plot',id('plot').querySelector('svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'94.svg'),svg.outerHTML)
 }}
for(const size of [8,32,128]){
 id('size').value=size
 for(const o of [0,1])for(let k=0;k<12;k++){
  id('slice').value=k;id('order').value=o
  let a=data.s[[size,k,o].join('-')]
  for(let r=0;r<24;r++){
   id('when').value=r
   report.window.show()
   assert(id('reading').textContent.includes('origin '+a.t[r]+' ·'))
   assert.equal(id('examples').rows.length,8)
   Array.from(id('examples').rows).forEach((row,i)=>{
      const p=a.pred[r][i],y=a.y[r]
      assert.deepEqual(Array.from(row.cells).map(x=>x.textContent),[data.names[i],a.obs[r][0].toFixed(4),i===5?'—':a.msg[r][i].toFixed(4),p.toFixed(4),y.toFixed(4),((p-y)**2).toFixed(4)])
   })
  }
 }
 for(const domain of [0,1])for(const mode of ['ensemble','individual'])for(const visit of [0,1])for(let m=0;m<8;m++){
  for(const [k,v] of Object.entries({domain,mode,visit,method:m}))id(k).value=v
  fire('method')
  const v=data.z[size+'-'+domain]
  assert.equal(id('stats').querySelector('.focus th').textContent,data.names[m])
  assert.equal(id('stats').rows[m].cells[1].textContent,v.mse[m][+(mode==='ensemble')].toFixed(6))
  if(m)assert.equal(id('stats').rows[m].cells[2].textContent,v[mode][data.names[m]].mean.toFixed(3))
  const curves=id('plot').querySelectorAll('polyline')
  assert.equal(curves.length,2)
  let yy=[v.curve[0][visit],v.curve[m][visit]],lo=Math.min(...yy.flat()),hi=Math.max(...yy.flat())
  curves.forEach((p,i)=>assert.deepEqual(p.getAttribute('points').split(' ').map(t=>+t.split(',')[1]),yy[i].map(y=>184-146*(y-lo)/(hi-lo||1))))
 }
}
console.log('94 cards and links, 192 comparison states and 1728 examples passed')
