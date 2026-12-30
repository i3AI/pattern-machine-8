const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/093/';
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'});
const doc=report.window.document,id=k=>doc.getElementById(k)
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
assert.equal(index.querySelectorAll('.entry').length,93);
assert(index.querySelector('.entry .'+doc.querySelector('.verdict').classList[1]));
assert(index.querySelector('.entry img').src.includes('093/plots/thumb.svg'));
assert.equal(index.querySelector('.entry p').textContent,doc.querySelector('.lead').textContent);
const mode=process.argv[2],f=x=>x.toFixed(4)
assert.equal(data.names.length,13)
assert(id('title').textContent.includes('Decision 128'))
if(!mode||isNaN(+mode)){
 if(mode)for(const [k,q] of Object.entries({arch:'.arch svg',plot:'.pair figure:nth-child(2) svg',profile:'#curve svg',th:'.pair figure svg'})){
  const svg=doc.querySelector(q);svg.setAttribute('xmlns','http://www.w3.org/2000/svg')
  fs.writeFileSync(path.join(mode,k+'93.svg'),svg.outerHTML)
 }
 console.log('verified links, notebook and default replay')
 process.exit(0)
}
const key=+mode
let count=0
for(let seed=0;seed<16;seed++)for(let j=0;j<10;j++){
 const m=(seed*10+j)%13,h=(seed+j)%2,metric=(seed+j*2)%3
 const z=data.samples[key][seed],v=data.brief[key],t=z.times[j],goal=z.goal[j]
 const params={setting:key,method:m,metric,seed,example:j,motor:h}
 for(const [k,i] of Object.entries(params))id(k).selectedIndex=i
 id(Object.keys(params)[(seed+j)%6]).dispatchEvent(new report.window.Event('change'))
 assert.equal(id('title').textContent,data.names[m]+' · Seed '+(89300+seed)+' · Decision '+t+' · Motor '+(h+1))
 const raw=v.raw[seed]
 assert(id('single').textContent.includes('Saving '+f(raw[8]-raw[m])+'.'))
 const rows=id('rows').querySelectorAll('tr')
 assert.equal(rows.length,13)
 rows.forEach((tr,k)=>{
  const a=z.action[j][k][h],p=a*z.slope[j][k][h]
  const cost=z.y[j][k].reduce((u,x,i)=>u+(x-goal[i])**2,0)/2
  assert.equal(tr.classList.contains('focus'),k===m)
  assert.deepEqual([...tr.children].map(x=>x.textContent),[data.names[k],String(a),f(goal[h]),f(p),f(z.y[j][k][h]),f(cost)])
  count++
 })
 const coeff=z.coeff[j][m]
 assert(id('effect').textContent.includes('half-difference '+f((z.plus[j][m][h]-z.minus[j][m][h])/2)))
 assert(id('effect').textContent.includes(f(coeff[h])+', '+f(coeff[h+2])))
 assert(Math.abs(z.input[j][0]*coeff[h]+z.input[j][1]*coeff[h+2]-z.slope[j][m][h])<1e-5)
 const ps=id('peers').children;assert.equal(ps.length,z.groups.length)
 z.groups.forEach((g,i)=>{
  assert.equal(ps[i].querySelector('span').className,'p'+g)
  assert(ps[i].textContent.includes(f(z.strength[i])))
  assert.equal(ps[i].textContent.includes('★'),i===z.best)
 })
 const c=v.curves[['cost','effect','active'][metric]]
 const top=Math.max(.1,Math.ceil(10*Math.max(...c.flatMap(a=>[a[m],a[8]])))/10)
 const lines=id('curve').querySelectorAll('polyline')
 for(const [i,b] of [8,m].entries())assert.equal(lines[i].getAttribute('points'),c.map((a,l)=>(63+(l+.5)*700/128)+','+(236-206*a[b]/top)).join(' '))
}
assert.equal(count,2080);console.log('matched',mode,count)
