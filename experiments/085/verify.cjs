const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/085/';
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
assert.equal(index.querySelectorAll('.entry').length,85);
assert(index.querySelector('.entry .partly'));
assert(index.querySelector('.entry img').src.includes('085/plots/thumb.svg'));
assert.equal(index.querySelector('.entry p').textContent,doc.querySelector('.lead').textContent);
const world=process.argv[2];
assert.equal(id('setting').selectedIndex,0)
assert.equal(id('example').selectedIndex,1)
if(!world){
 console.log('links and defaults verified');process.exit(0);
}
send('setting',world);
const c=data.examples[world],w=Number(world),n=w<2?8:32,k=['Motion','Tone'][w%2]+n;
const check=(v,target)=>{if(Array.isArray(v)){assert.equal(v.length,target.length);v.forEach((z,i)=>check(z,target[i]))}else if(typeof v==='object'){for(const z in v)check(v[z],target[z])}else if(typeof v==='number')assert(Math.abs(v-target)<.00000051);else assert.equal(v,target)};
let count=0;
for(let j=0;j<12;j++){
 send('seed',j);
 const raw=JSON.parse(read(base+'examples/'+[88500+j,n,w%2].join('-')+'.json'));
 for(const h of ['Linked','Private']){
  send('world',h)
  for(let q=0;q<5;q++){
   id('example').selectedIndex=q;id('example').dispatchEvent(new report.window.Event('change'));
   const e=c[j][h][q],expected=raw[h][q];
   for(const key of Object.keys(expected)){
     const v=e[key];check(Array.isArray(v)?v.slice(0,expected[key].length):v,expected[key])
   }
   assert(id('input').textContent.includes('Decision '+e.t+' · Visit '+e.visit));
   assert.equal(id('model').length,h==='Linked'?19:16)
   for(let m=0;m<e.choice.length;m++){
     send('model',m);
     const a=e.choice[m],p=m<12?e.port[m]:m<16?m-12:e.port[m-4];
     const cells=[...id('samples').querySelectorAll('[aria-current=true] td')].map(el=>el.textContent);
     assert.deepEqual(cells,[String(p+1),String(a+1),e.pred[m][a].toFixed(4),e.pay[a].toFixed(4),(Math.max(...e.pay)-e.pay[a]).toFixed(4)]);
     assert(id('at').textContent.startsWith(data.names[m]+' · '));
     assert(!id('profile').innerHTML.includes('NaN'));assert.equal(id('profile').querySelectorAll('rect').length,75);
     const txt=[...id('plot').querySelectorAll('text')].map(el=>el.textContent);
     for(let b=0;b<8;b++)assert.equal(txt[4+b*3],e.pred[m][b].toFixed(4));
     const ci=m<10?m:m<16?0:m-6,u=m===11?e.lag:e.issued[ci];
     const chosen=u.indexOf(Math.max(...u))
     assert.equal(+id('unit').value,chosen+1);count++;
     const b=(3*m+j+5*q)%36;send('unit',b+1,'input');
     assert.equal(id('value').textContent,'Coordinate '+(b+1)+' · At choice '+u[b].toFixed(4)+' · For learning '+e.teach[ci][b].toFixed(4));count++
   }
  }
 }
}
console.log(k,count,'states');
