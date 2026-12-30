const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/136/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,136)
const card=index.querySelector('.entry')
assert.equal(card.getAttribute('href'),base+'report.html')
assert.equal(card.querySelector('img').getAttribute('src'),base+'plots/thumb.svg')
for(const [a,b] of [['h3','h1'],['.verdict','.verdict'],['p','.lead'],['.kicker','.kicker']])
 assert.equal(card.querySelector(a).textContent,doc.querySelector(b).textContent)
assert(card.querySelector('.verdict.partly,.verdict.held,.verdict.not,.verdict.open'))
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'136.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const select=(k,v)=>{if(id(k).selectedIndex!==v){id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}}
let ledgers=0,forecasts=0
const fmt=x=>x.toFixed(5)
for(let i=0;i<(process.argv[2]==="--quick"?3:36);i++){
 select('world',Math.floor(i/3));select('size',i%3)
 const r=data.runs[i]
 for(const j of [1,0]){
   select('side',j)
   const names=['Peer','Own','Fixed']
   const a=r.axis.axis.at(-1)
   assert(id('alignmentText').textContent.includes(r.axis.lead[0]?'Link':'Invert'))
   const lines=id('alignment').querySelectorAll('polyline')
   for(let m=0;m<3;m++){
     assert(id('alignmentText').textContent.includes(names[m]+' '+fmt(a[m][j])))
     assert.deepEqual(lines[m].getAttribute('points').split(' '),r.axis.axis.map((p,k)=>(56+31*k)+','+(214-170*p[m][j])))
   }
 }
 for(let k=0;k<78;k++){
    select('visit',Math.floor(k/6));select('tick',k%6)
    for(let m=0;m<9;m++){
        select('model',m)
        const curves=r.curve[Math.floor(k/6)][0]
        assert.equal(id('dynamic').querySelectorAll('circle').length,new Set([0,3,4,m]).size)
        assert.equal(id('dynamic').querySelector('polyline').getAttribute('points').split(' ').length,curves[m].length)
        assert(id('desc').textContent.includes(data.names[m]+' '+fmt(curves[m].at(-1))))

    }
    for(const d of [1,2,0]){
        select('metric',d)
        assert(id('desc').textContent.includes(data.names[8]+' '+fmt(r.curve[Math.floor(k/6)][d][8].at(-1))))
    }
    for(let s=0;s<8;s++){
        select('sensor',s)
        const a=r.samples[0][k],b=s-s%4,row=v=>v.map(fmt).join('  ')
        assert(id('reading').textContent.endsWith('target '+fmt(a[s][2])))
        assert(id('actual').textContent.startsWith('Site input '+row(a.slice(b,b+4).map(x=>x[0]))))
        for(let m=0;m<9;m++){
            const x=r.samples[m][k][s]
            assert.deepEqual(Array.from(id('samples').children[m].children,e=>e.textContent),
                [data.names[m],row(x.slice(7,11)),fmt(x[11]),fmt(x[1]),fmt(x[5]),fmt(x[5]*x[6]),fmt(x[4]),fmt((x[4]-x[2])**2)])
            forecasts++
        }
        ledgers++
    }
 }
}
console.log({ledgers,forecasts})
