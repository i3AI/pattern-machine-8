const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/121/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,121)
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
if(process.argv[2] && process.argv[2]!=="--quick"){
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'121.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const select=(k,v)=>{if(id(k).selectedIndex!==v){id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}}
let ledgers=0,forecasts=0
const fmt=x=>x.toFixed(5)
for(let i=0;i<(process.argv[2]==="--quick"?3:36);i++){
 select('world',Math.floor(i/3));select('size',i%3)
 const r=data.runs[i]
 for(let k=0;k<65;k++){
    select('visit',Math.floor(k/5));select('tick',k%5)
    for(let m=0;m<6;m++){
        select('model',m)
        const a=r.levels[m][k]
        assert.equal(id('ledger').textContent,a.map((v,j)=>(j===a.length-1?'Root':'Level '+(j+1))+' '+fmt(v)).join(' · '))
        assert(id('label').textContent.endsWith(fmt(a.reduce((v,w)=>v+w,0))))
        assert.equal(id('bar').children.length,a.length)
        const curves=r.curve[Math.floor(k/5)]
        assert.equal(id('dynamic').querySelectorAll('circle').length,new Set([0,1,4,m]).size)
        assert.equal(id('dynamic').querySelector('polyline').getAttribute('points').split(' ').length,curves[m].length)
        assert(id('desc').textContent.includes(data.names[m]+' '+fmt(curves[m].at(-1))))
        const vals=r.local[k][m]
        assert.equal(id('groups').children.length,vals.length)
        assert.equal(id('strength').textContent,'Top '+fmt(r.root[k][m])+' · lowest level '+fmt(vals.reduce((a,b)=>a+b)/vals.length))
        assert(id('groups').lastChild.title.includes(fmt(vals.at(-1))))
        ledgers++
    }
    for(let s=0;s<4;s++){
        select('sensor',s)
        assert.equal(id('reading').textContent,'Tick '+r.t[k]+' · sensor '+s+' · input '+fmt(r.x[k][s])+' · next reading '+fmt(r.y[k][s]))
        for(let m=0;m<9;m++){
           const p=r.p[m][k][s]
           assert.deepEqual(Array.from(id('samples').children[m].children,e=>e.textContent),[data.names[m],fmt(p),fmt((p-r.y[k][s])**2)])
           forecasts++
        }
    }
 }
}
console.log({ledgers,forecasts})
