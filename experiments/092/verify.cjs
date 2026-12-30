const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/092/';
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
assert.equal(index.querySelectorAll('.entry').length,92);
assert(index.querySelector('.entry .'+doc.querySelector('.verdict').classList[1]));
assert(index.querySelector('.entry img').src.includes('092/plots/thumb.svg'));
assert.equal(index.querySelector('.entry p').textContent,doc.querySelector('.lead').textContent);
const mode=process.argv[2],f=x=>x.toFixed(4)
assert.equal(data.names.length,6)
assert(id('title').textContent.includes('Decision 3456'))
if(!mode||isNaN(+mode)){
 if(mode)for(const [k,q] of Object.entries({arch:'.arch svg',plot:'.pair figure:nth-child(2) svg',profile:'#curve svg',th:'.pair figure svg',third:'#diagnosis .pair svg'})){
  const svg=doc.querySelector(q);svg.setAttribute('xmlns','http://www.w3.org/2000/svg')
  fs.writeFileSync(path.join(mode,k+'92.svg'),svg.outerHTML)
 }
 console.log('verified links, notebook and default replay')
 process.exit(0)
}
const key=+mode
let count=0
for(let seed=0;seed<16;seed++)for(let j=0;j<10;j++){
 const m=(seed*10+j)%6,h=(seed+j)%6,metric=(seed+j*2)%3,w=m===4?1:0
 const z=data.samples[key][seed],v=data.brief[key],t=z.times[j],goal=z.goal[j]
 const params={variant:Math.floor(key/12),setting:Math.floor((key%12)/3),schedule:key%3,method:m,metric,seed,example:j,motor:h}
 for(const [k,i] of Object.entries(params))id(k).selectedIndex=i
 id(Object.keys(params)[(seed+j)%8]).dispatchEvent(new report.window.Event('change'))
 assert.equal(id('title').textContent,data.names[m]+' · Seed '+(89200+seed)+' · Decision '+t+' · Motor '+(h+1))
 const raw=v.raw[seed]
 assert(id('single').textContent.includes('Saving '+f(raw[5]-raw[m])+'.'))
 const rows=id('rows').querySelectorAll('tr')
 assert.equal(rows.length,6)
 rows.forEach((tr,k)=>{
  const a=z.action[j][k][h],p=z.base[j][h]+a*z.slope[j][k][h]
  const cost=z.y[j][k].reduce((u,x,i)=>u+(x-goal[i])**2,0)/6
  assert.equal(tr.classList.contains('focus'),k===m)
  assert.deepEqual([...tr.children].map(x=>x.textContent),[data.names[k],String(a),f(goal[h]),f(p),f(z.y[j][k][h]),f(cost)])
  count++
 })
 const values=[z.msg[j][m],z.action[j][m],goal,z.base[j].map((x,i)=>x+z.action[j][m][i]*z.slope[j][m][i]),z.y[j][m]]
 assert.deepEqual([...id('inputs').querySelectorAll('td')].map(a=>a.textContent),values.flat().map(f))
 assert(id('effect').textContent.includes('half-difference '+f((z.plus[j][m][h]-z.minus[j][m][h])/2)))
 const helper=[z.inputs[j][w],z.slopes[j][w],z.requests[j],z.helper[j][w],z.levels[j][w]]
 assert.deepEqual([...id('observed').querySelectorAll('td')].map(a=>a.textContent),helper.flat().map(f))
 assert(id('helper').textContent.includes(f(z.forecast[j][w])+'. Actual total '+f(z.levels[j][w].reduce((a,b)=>a+b,0))))
 const c=v.curves[['cost','effect','helperCost'][metric]],ref=metric===2?2:5,sel=metric===2?w:m
 const top=Math.max(.1,Math.ceil(10*Math.max(...c.flatMap(a=>[a[sel],a[ref]])))/10)
 const lines=id('curve').querySelectorAll('polyline')
 for(const [i,b] of [ref,sel].entries())assert.equal(lines[i].getAttribute('points'),c.map((a,l)=>(63+(l*128+64)*700/4096)+','+(236-206*a[b]/top)).join(' '))
}
assert.equal(count,960);console.log('matched',mode,count)
