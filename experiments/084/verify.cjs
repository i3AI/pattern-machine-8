const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom');
const read=p=>fs.readFileSync(p,'utf8');
const index=new JSDOM(read('index.html')).window.document;
const base='experiments/084/';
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
assert.equal(index.querySelectorAll('.entry').length,84);
assert(index.querySelector('.entry .partly'));
assert(index.querySelector('.entry img').src.includes('084/plots/thumb.svg'));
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
 check(c[j],JSON.parse(read(base+'examples/'+[88400+j,n,w%2].join('-')+'.json')));
 for(const h of ['Linked','Private']){
  send('world',h)
  for(let q=0;q<5;q++){
   id('example').selectedIndex=q;id('example').dispatchEvent(new report.window.Event('change'));
   const e=c[j][h][q];assert(id('input').textContent.includes('Decision '+e.t+' · Visit '+e.visit));
   for(let m=0;m<14;m++){
     send('model',m);
     const a=e.choice[m],p=m<8?e.port[m]:m<10?e.port[0]:m-10;
     const cells=[...id('samples').querySelectorAll('[aria-current=true] td')].map(el=>el.textContent);
     assert.deepEqual(cells,[p<0?'—':String(p+1),String(a+1),e.pred[m][a].toFixed(4),e.pay[a].toFixed(4),(Math.max(...e.pay)-e.pay[a]).toFixed(4)]);
     assert(id('at').textContent.startsWith(data.names[m]+' · '));
     assert(!id('profile').innerHTML.includes('NaN'));assert.equal(id('profile').querySelectorAll('rect').length,49+(p>=0));
     const txt=[...id('profile').querySelectorAll('text')].map(el=>el.textContent);
     for(let b=0;b<8;b++)assert.equal(txt[19+b*3],e.pred[m][b].toFixed(4));
     count++
   }
  }
 }
}
console.log(k,count,'states');
