const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/105/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,105)
const card=index.querySelector('.entry')
assert.equal(card.getAttribute('href'),base+'report.html')
assert.equal(card.querySelector('img').getAttribute('src'),base+'plots/thumb.svg')
for(const [a,b] of [['h3','h1'],['.verdict','.verdict'],['p','.lead'],['.kicker','.kicker']])
 assert.equal(card.querySelector(a).textContent,doc.querySelector(b).textContent)
assert(card.querySelector('.verdict.held'))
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'105.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
let events=0,scored=0,forecasts=0
const sg=x=>x>0?'+1':'−1';
for(let i=0;i<24;i++){
 const n=[16,80][i%2],a=data.s[i]
 id('size').value=i%2;id('world').value=Math.floor(i/2)
 for(let t=0;t<6;t++){
  id('stage').value=t;w.reset()
  for(let [q,r] of a.trials[t].entries())for(let m=0;m<2;m++)for(let goal of [1,-1]){
   id('goal').value=goal>0?0:1;id('method').value=m;id('event').value=q;w.draw()
   let [x,y,c,z]=r.lab,noise=z/(c>0?x:y)
   for(let j=0;j<5;j++){
    let [a,b,u,v]=r.v[j].slice(4*m).map(Number),pick=Math.abs(u)>Math.abs(v)?0:1
    let action=Math.sign(pick?v:u)*goal,sel=Math.sign(b)*goal
    let pair=[x,y];pair[pick]=action
    let result=noise*pair[c===1?0:1],cells=id('actions').rows[j].cells
    assert.equal(cells[1].textContent,sg(a*z)+(Math.sign(a*z)==c?' ✓':' ×'))
    assert.equal(cells[2].textContent,sg(sel)+' → '+sg(noise*(sel>0?x:y)))
    assert.equal(cells[5].textContent,(pick?'y':'x')+' = '+sg(action))
    assert.equal(cells[6].textContent,sg(result)+(goal===result?' ✓':' ×'))
   }
   events++
  }
 }
 for(const [q,b] of Object.values(data.z[n].probe).entries())for(let m=0;m<4;m++){
  id('window').value=q;id('metric').value=m;w.compare()
  for(let j=0;j<5;j++){
   const row=id('values').rows[j],s=b[['Recovery','Selector','Source','Short'][m]][j]
   assert.equal(row.cells[1].textContent,(100*s.mean).toFixed(1))
   assert.equal(row.cells[4].textContent,(100*s.values[Math.floor(i/2)]).toFixed(1))
  }
  scored++
 }
 for(let q=0;q<35;q++)for(let j=0;j<3;j++){
  id('visit').value=Math.floor(q/7);id('tick').value=q%7;id('who').value=j;w.replay()
  for(let m=0;m<5;m++){
   const row=id('samples').rows[m]
   assert.deepEqual([...row.cells].slice(1,4).map(v=>v.textContent),[a.x[q][j],a.p[m][q][j],a.y[q][j]].map(v=>v.toFixed(5)))
   forecasts++
  }
 }
}
console.log('105 cards, links, query views, comparisons and forecasts',events,scored,forecasts)
