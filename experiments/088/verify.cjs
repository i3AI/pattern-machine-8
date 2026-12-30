const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/088/';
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
assert.equal(index.querySelectorAll('.entry').length,88);
assert(index.querySelector('.entry .not'));
assert(index.querySelector('.entry img').src.includes('088/plots/thumb.svg'));
assert.equal(index.querySelector('.entry p').textContent,doc.querySelector('.lead').textContent);
const world=process.argv[2];
assert.equal(id('setting').selectedIndex,0)
assert.equal(id('example').selectedIndex,6)
if(!world){
 console.log('links and defaults verified');process.exit(0);
}
send('setting',world);
const c=data.examples[world],w=Number(world),n=w<2?8:32,k=['Motion','Tone'][w%2]+n;
const check=(v,target)=>{if(Array.isArray(v)){assert.equal(v.length,target.length);v.forEach((z,i)=>check(z,target[i]))}else if(typeof v==='object'){for(const z in v)check(v[z],target[z])}else if(typeof v==='number')assert(Math.abs(v-target)<.00000051);else assert.equal(v,target)};
let count=0;
for(let j=0;j<12;j++){
 send('seed',j);
 const raw=JSON.parse(read(base+'examples/'+[88800+j,n,w%2].join('-')+'.json'));
 check(c[j],raw);
 for(let mode=0;mode<2;mode++)for(let q=0;q<8;q++){
  id('world').selectedIndex=mode;id('world').dispatchEvent(new report.window.Event('change'));
  id('example').selectedIndex=q;id('example').dispatchEvent(new report.window.Event('change'));
  const e=c[j][mode][q];
  assert(id('input').textContent.startsWith('Decision '+e.t+' · '+e.law));
  for(let m=0;m<8;m++){
   send('model',m);
   const a=e.choice[m],v=e.pay[a],u=v-(e.t<5120?2*(e.measured[m]-e.goal)**2+(m<5 ? .05 : 0):0);
   const cells=[...id('samples').querySelectorAll('[aria-current=true] td')].map(el=>el.textContent);
   assert.deepEqual(cells,[String(e.port[m]+1),String(e.horizon[m]),String(a+1),...[e.pred[m][a],v,e.future[m][a],e.actual[m],u].map(x=>x.toFixed(4))]);
   assert(id('at').textContent.startsWith(data.names[m]+' · '));
   for(const svg of ['profile','plot'])assert(!/NaN|undefined|Infinity/.test(id(svg).innerHTML))
   for(const x of [e.inc[m],e.alt[m],e.cost[m]])assert(id('plot').textContent.includes(x.toFixed(4)));
   assert(id('sensors').textContent.includes(e.motor[m].map(x=>x.toFixed(4)).join(' ')));
   assert(id('sensors').textContent.includes(e.reading[e.port[m]].map(x=>x.toFixed(4)).join(' ')));
   assert(id('sensors').textContent.includes(e.panel[m].map(x=>x.toFixed(4)).join(' ')));
   assert(id('at').textContent.includes(e.cos[m].toFixed(4)));
   assert(id('sign').textContent.includes(e.measured[m].toFixed(4)));
   if(m<5&&q<7)assert(id('sign').textContent.includes(e.diag[m][0].toFixed(4)));
   const opts=[...id('options').querySelectorAll('tbody tr')];assert.equal(opts.length,8);
   for(let b=0;b<8;b++)assert.deepEqual([...opts[b].cells].slice(1,4).map(x=>x.textContent),[e.pred[m][b],e.pay[b],e.future[m][b]].map(x=>x.toFixed(4)));
   count++;
   const i=(3*m+j+5*q)%29;send('cursor',i-12,'input');
   assert.equal(id('value').textContent,'Decision '+(e.t+i-12)+' · Level '+e.level[m][i].toFixed(4)+' · Arriving now '+e.arrive[m][i].toFixed(4)+' · Issued '+e.receipt[m][i].toFixed(4)+' for decision '+(e.t+i-12+e.offset[i]));count++
  }
 }
}
console.log(k,count,'states');
