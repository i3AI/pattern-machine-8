const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/131/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,131)
const card=index.querySelector('.entry')
assert.equal(card.getAttribute('href'),base+'report.html')
assert.equal(card.querySelector('img').getAttribute('src'),base+'plots/thumb.svg')
for(const [a,b] of [['h3','h1'],['.verdict','.verdict'],['p','.lead'],['.kicker','.kicker']])
 assert.equal(card.querySelector(a).textContent,doc.querySelector(b).textContent)
assert(card.querySelector('.verdict.not'))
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'131.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const select=(k,v)=>{if(id(k).selectedIndex!==v){id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}}
let ledgers=0,forecasts=0
const fmt=x=>x.toFixed(5)
for(let i=0;i<(process.argv[2]==="--quick"?3:36);i++){
 select('world',Math.floor(i/3));select('size',i%3)
 const r=data.runs[i]
 for(let k=0;k<60;k++){
    select('visit',Math.floor(k/5));select('tick',k%5)
    for(let m=0;m<8;m++){
        select('model',m)
        const sel=[0,2,3,4,5].indexOf(m),v=Math.floor(k/5)
        const order=r.orders[Math.floor(r.t[k]/16384)][Math.max(0,sel)]
        assert.equal(id('links').children.length,order.length/2)
        const group=r.groups[v-6]
        for(let j=0;j<order.length;j+=2){
           const a=order[j],b=order[j+1]
           assert.equal(id('links').children[j/2].textContent,a+' ↔ '+b+(group?' · '+group[a]+' / '+group[b]:''))
        }
        const curves=r.curve[Math.floor(k/5)]
        assert.equal(id('dynamic').querySelectorAll('circle').length,new Set([0,2,5,m]).size)
        assert.equal(id('dynamic').querySelector('polyline').getAttribute('points').split(' ').length,curves[m].length)
        assert(id('desc').textContent.includes(data.names[m]+' '+fmt(curves[m].at(-1))))

    }
    for(let s=0;s<8;s++){
        select('sensor',s)
        const a=r.samples[0][k],b=s-s%4,row=v=>v.map(fmt).join('  ')
        assert.equal(id('actual').textContent,'Completed input '+row(a.slice(b,b+4).map(x=>x[0]))+' · target '+fmt(a[s][2]))
        assert(id('rule').textContent.includes(row(a[s].slice(11))))
        for(let m=0;m<8;m++){
            const x=r.samples[m][k][s]
            assert.deepEqual(Array.from(id('samples').children[m].children,e=>e.textContent),
                [data.names[m],row(x.slice(7,11)),fmt(x[5]),fmt(x[5]*x[6]),fmt(x[4]),fmt((x[4]-x[2])**2)])
            forecasts++
        }
        ledgers++
    }
 }
}
console.log({ledgers,forecasts})
