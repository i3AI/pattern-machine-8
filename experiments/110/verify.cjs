const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/110/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,110)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'110.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const sign=x=>x>0?'+1':'−1',fmt=x=>x.toFixed(5)
const cells=(id0,m)=>Array.from(id(id0).children[m].children,x=>x.textContent)
const select=(k,v)=>{id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}
let count=0,live=0
for(let i=0;i<24;i++){
 select('world',i>>1);select('size',i%2)
 const r=data.runs[i],result=x=>sign(x)+(x===r.goal?' hit':' miss')
 for(let j=0;j<6;j++){
  select('visit',j)
  for(let b=0;b<5;b++){
   select('sample',b)
   const z=r.cases[j][b]
   assert(id('reading').textContent.includes('Tick '+z.t+' · x '+sign(z.x[0])+' · y '+sign(z.x[1])+' · cue '+sign(z.x[2])))
   assert(id('reading').textContent.endsWith('target at t + 7 '+sign(z.target)))
   for(let m=0;m<5;m++){
    assert.deepEqual(cells('samples',m),[data.names[m],fmt(z.forecast[m]),(z.addr[m]?'y ':'x ')+sign(z.z[m]),result(z.answer[m]),fmt(z.slope[m]),sign(z.cue[m]),result(z.response[m])])
    count++
   }
  }
  for(let t=0;t<4;t++)for(let c=0;c<3;c++){
   select('time',t);select('sensor',c)
   const a=j*4+t
   for(let m=0;m<5;m++){
    assert.deepEqual(cells('live',m),[data.names[m],String(r.t[a]),...['x','p','y'].map(k=>fmt(r[k][m][a][c]))]);live++
   }
  }
 }
}
console.log({count,live})
