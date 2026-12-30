const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/099/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,99)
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
assert(id('label').textContent.includes('10982'))
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['plot',id('plot').querySelector('svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'99.svg'),svg.outerHTML)
 }}



let profiles=0,examples=0,tables=0
for(const d of [4,8]){
 id('distance').value=d;id('range').value=d
 for(const w of [2,6])for(let k=0;k<13;k++)for(let m=0;m<4;m++)for(let v=0;v<2;v++){
    id('wait').value=w;id('method').value=m;id('world').value=k;id('metric').value=v
    report.window.profile()
    let key=d+'-'+w,arr=(k?data.b[k-1][key]:data.z[key].effect)[m].map(row=>row.map(a=>a[v]))
    const lo=Math.min(0,...arr.flat()),hi=Math.max(.00001,...arr.flat())
    assert.equal(id('plot').querySelectorAll('polyline').length,2)
    id('plot').querySelectorAll('polyline').forEach((p,j)=>{
       assert.deepEqual(p.getAttribute('points').split(' ').map(r=>+r.split(',')[1]),arr[j].map(y=>190-154*(y-lo)/(hi-lo)))
    })
    profiles++
 }
 for(const tag of Array.from(id('case').options,r=>r.value))for(const w of ['first','early','late','all']){
    id('case').value=tag;id('window').value=w;fire('window')
    const v=data.z[d+'-'+tag][w]
    for(let i=0;i<10;i++)assert.equal(id('stats').rows[i].cells[1].textContent,v.mse[i].toFixed(5))
    tables++
 }
}
for(let i=0;i<48;i++){
 const u=data.s[i],o=i%2
 id('seed').value=Math.floor(i/4);id('order').value=o;id('span').value=i%4<2?4:8
 for(let t=0;t<40;t++)for(let j=0;j<3;j++){
   id('sample').value=t;id('site').value=j;report.window.replay()
   assert(id('label').textContent.includes('origin '+u.t[t]+' ·'))
   if(!j){
    assert.deepEqual(Array.from(id('logic').querySelectorAll('strong'),x=>x.textContent),u.bank[t].map(v=>v.toFixed(2)))
    let h=Math.floor(t/8)
    if(h%2===0)assert.equal(id('logic').querySelector('.focus small').textContent,'Wait '+(2+4*(o^(h===2?1:0))))
   }
   for(let m=0;m<10;m++){
    const c=id('rows').rows[m].cells,p=u.p[t][j][m]
    assert.equal(c[1].textContent,u.x[t][j].toFixed(3));assert.equal(c[2].textContent,p.toFixed(4))
    assert.equal(c[3].textContent,u.y[t][j].toFixed(3));assert.equal(c[4].textContent,((p-u.y[t][j])**2).toFixed(4))
   }
   examples++
 }
}
console.log('99 cards and links, profiles, windows, replay states',profiles,tables,examples)
