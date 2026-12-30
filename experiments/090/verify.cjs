const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/090/';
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
assert.equal(index.querySelectorAll('.entry').length,90);
assert(index.querySelector('.entry .not'));
assert(index.querySelector('.entry img').src.includes('090/plots/thumb.svg'));
assert.equal(index.querySelector('.entry p').textContent,doc.querySelector('.lead').textContent);
const mode=process.argv[2];
assert.equal(Object.keys(data.samples).length,384)
assert.equal(id('event').value,'Private')
assert.equal(id('seed').selectedIndex,7)
assert(id('title').textContent.includes('Block 331'))
id('help').click()
assert(id('title').textContent.includes('Block 312'))
assert.equal(id('seed').selectedIndex,4)
id('harm').click()
if(!mode||isNaN(+mode)){
 if(mode){
 for(const [k,q] of Object.entries({arch:'.arch svg',plot:'.pair figure:nth-child(2) svg',profile:'#traces svg',th:'.pair figure svg'})){
  const svg=doc.querySelector(q);svg.setAttribute('xmlns','http://www.w3.org/2000/svg');fs.writeFileSync(path.join(mode,k+'90.svg'),svg.outerHTML)
 }}
 console.log('links, summary and shortcuts verified');process.exit(0)
}
let n=0
const records=JSON.parse(read(base+'examples'+mode+'.json'))
function check(a,b){
 if(typeof b==='number')assert(Math.abs(a-b)<.00000051)
 else if(typeof b==='string')assert.equal(a,b)
 else for(let k of Object.keys(b))check(a[k],b[k])
}
records.forEach((r,i)=>{
 const e=data.samples[[r.job,r.seed,r.site%2,r.event].join('-')];check(e,r)
 for(const [k,v] of Object.entries({size:Math.floor(r.job/2),condition:r.job%2,src:r.site%2,seed:r.seed}))id(k).selectedIndex=v
 id('event').value=r.event
 for(let m=0;m<11;m++){
  id('method').selectedIndex=m
  const t=(i+7*m)%16
  send('tick',t+1,'input')
  const h=1-e.h[t],b=e.choice[m][t],target=e.target[t][h],p=e.forecast[m][t][h]
  assert.equal(id('title').textContent,data.names[m]+' · Unit '+(e.site+1)+' · Block '+(e.b+1)+' · Read '+e.rd[m]+' · Write '+e.wr[m])
  assert.deepEqual([...id('rows').querySelectorAll('tr.focus td')].map(x=>x.textContent),[String(e.rd[m]),String(b+1),e.input[t][b].toFixed(4),p.toFixed(4),target.toFixed(4),((target-p)**2).toFixed(4),String(e.wr[m])])
  assert(id('msg').textContent.includes(e.teach.includes(t)?'after prediction':'No answer'))
  assert(id('math').textContent.includes(e.d[m].toFixed(4)))
  assert(id('fork').textContent.includes(e.adv.toFixed(4)))
  assert.equal(id('parts').children.length,e.prev.length)
  const lines=id('traces').querySelectorAll('polyline')
  for(let a=0;a<2;a++){
   const pts=lines[a].getAttribute('points').split(' ')
   for(let j=0;j<16;j++)assert.equal(pts[j],(50+44*j)+','+(103-81*(a?e.forecast[m]:e.target)[j][1-e.h[j]]))
  }
  n++
 }
})
assert.equal(n,1056);console.log('matched',mode,n)
