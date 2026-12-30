const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/089/';
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'});
const doc=report.window.document, id=k=>doc.getElementById(k),send=(k,v,t='change')=>{id(k).value=v;id(k).dispatchEvent(new report.window.Event(t))};
assert.equal(index.querySelector('.entry h3').textContent,doc.querySelector('h1').textContent);
for(const [d,dir] of [[index,'.'],[doc,base]]){
 const ids=[...d.querySelectorAll('[id]')].map(el=>el.id);
 assert.equal(new Set(ids).size,ids.length);
 for(const el of d.querySelectorAll('[href],[src]')){
  const [p,frag]=(el.getAttribute('href')||el.getAttribute('src')).split('#');
  if(p)assert(fs.existsSync(path.join(dir,p)),p);
  if(frag)assert((p?index:d).getElementById(frag),frag);
 }
}
const data=JSON.parse(id('data').textContent);
assert.equal(index.querySelectorAll('.entry').length,89);
assert(index.querySelector('.entry .not'));
assert(index.querySelector('.entry img').src.includes('089/plots/thumb.svg'));
assert.equal(index.querySelector('.entry p').textContent,doc.querySelector('.lead').textContent);
const mode=process.argv[2]
assert.equal(id('length').selectedIndex,1)
assert.equal(id('example').selectedIndex,4)
assert(id('title').textContent.startsWith('Joint · Tick'))
assert.equal(data.samples.length,1152)
if(!mode||isNaN(+mode)){
 if(mode){
 for(const [k,q] of Object.entries({arch:'.arch svg',plot:'.plots figure:nth-child(2) svg',profile:'#view svg',th:'.plots figure svg'})){
  const svg=doc.querySelector(q);svg.setAttribute('xmlns','http://www.w3.org/2000/svg');fs.writeFileSync(path.join(mode,k+'89.svg'),svg.outerHTML)
 }}
 console.log('links, summary and defaults verified');process.exit(0)
}
let n=0
const records=JSON.parse(read(base+'examples.json'))
function check(a,b){
 if(typeof b==='number')assert(Math.abs(a-b)<.00000051)
 else for(let k of Object.keys(b))check(a[k],b[k])
}
records.forEach((r,i)=>{
 if(Math.floor(i/288)!==+mode)return
 const e=data.samples[i];check(e,r)
 for(const [key,j] of Object.entries({length:r.i>1?1:0,start:r.i%2,src:r.src,visit:r.visit,seed:r.k,example:r.ex}))id(key).selectedIndex=j
 for(let m=0;m<8;m++){
  id('model').selectedIndex=m;id('model').dispatchEvent(new report.window.Event('change'))
  const h=e.hidden,b=e.choice[[0,1,2,3,4,1,0,0][m]],target=e.target[h],p=e.f[m][h];
  assert.equal(id('title').textContent,data.names[m]+' · Tick '+(r.t+1)+' · Predict tick '+(r.t+2)+' · Hidden channel '+(h+1))
  const cells=[...id('rows').querySelectorAll('tr.focus td')].map(t=>t.textContent)
  assert.deepEqual(cells,[m===7?'—':String(b+1),m===7?'—':e.y[b].toFixed(4),p.toFixed(4),target.toFixed(4),((p-target)**2).toFixed(4)])
  assert(!/NaN|Infinity|undefined/.test(id('view').textContent))
  const xs=[...id('view').querySelectorAll('text')].map(q=>q.textContent)
  assert.deepEqual(xs.slice(-8),e.target.map(v=>v.toFixed(2)))
  assert.deepEqual(xs.slice(-17,-9),e.f[m].map(v=>v.toFixed(2)))
  assert.deepEqual(xs.slice(-26,-18),e.y.map((v,j)=>(j===e.ref||(m!==7&&j===b))?v.toFixed(2):'·'))
  assert.equal(id('bids').children.length,6)
  n++
 }
})
assert.equal(n,2304);console.log('matched',mode,n)
