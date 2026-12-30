const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/106/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,106)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'106.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
let views=0,preds=0
const close=(x,y)=>assert(Math.abs(+x-y)<.000051, x+' != '+y)
for(const [i,a] of data.runs.entries()){
 id('size').selectedIndex=i%2;id('world').selectedIndex=i>>1
 for(const [j,t] of a.trials.entries()){
  id('visit').selectedIndex=Math.floor(j/6);id('dist').selectedIndex=Math.floor(j/3)%2;id('sample').selectedIndex=j%3
  for(let reset of [true,false])for(let k=0;k<4;k++){
   id('reset').checked=reset;id('signs').selectedIndex=k
   id('signs').dispatchEvent(new w.Event('change'))
   assert(id('info').textContent.includes('tick '+t.b+' · section '+t.r))
   for(let m=0;m<8;m++){
    const v=reset&&[0,5].includes(m)?t.reset[+!!m]:t.y[m]
    let alpha=0,beta=0
    for(let u=0;u<=6;u+=2){
     alpha+=(v[u+1]-v[u])*(u>=4?1:-1)/8
     beta+=(v[u+1]-v[u])*(u%4?-1:1)/(-8)
    }
    const r=id('actions').rows[m].cells
    assert.equal(data.names[m],r[0].textContent)
    close(r[1].textContent,v[k*2]);close(r[2].textContent,v[k*2+1])
    close(r[3].textContent,v[k*2+1]-v[k*2])
    close(r[4].textContent,.8*t.lab[4]*(alpha-beta)-alpha**2-beta**2)
   }
   views++
  }
 }
 for(let t=0;t<45;t++)for(let j=0;j<4;j++){
  id('site').selectedIndex=j;id('moment').selectedIndex=t;w.draw()
  assert(id('reading').textContent.includes('tick '+a.t[t]+' →'))
  for(let m=0;m<8;m++){
   const r=id('samples').rows[m].cells
   close(r[1].textContent,a.x[t][j]);close(r[2].textContent,a.p[m][t][j]);close(r[3].textContent,a.y[t][j])
   close(r[4].textContent,(a.y[t][j]-a.p[m][t][j])**2)
   preds++
  }
 }
}
console.log('106 cards, links, query views and live forecasts',views,preds)
