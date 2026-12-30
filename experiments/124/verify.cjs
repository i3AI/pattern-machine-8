const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/124/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,124)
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
 const save=(name,svg)=>fs.writeFileSync(path.join(process.argv[2],name+'124.svg'),svg.outerHTML)
 save('arch',doc.querySelector('.arch svg'));save('th',doc.querySelector('.pair svg'));save('text',doc.querySelectorAll('.pair svg')[1])
}
const w=report.window
const select=(k,v)=>{if(id(k).selectedIndex!==v){id(k).selectedIndex=v;id(k).dispatchEvent(new w.Event('change'))}}
let ledgers=0,forecasts=0
const fmt=x=>x.toFixed(5)
for(let i=0;i<(process.argv[2]==="--quick"?3:36);i++){
 select('world',Math.floor(i/3));select('size',i%3)
 const r=data.runs[i]
 for(let k=0;k<115;k++){
    select('visit',Math.floor(k/5));select('tick',k%5)
    for(let m=0;m<9;m++){
        select('model',m)
        const curves=r.curve[Math.floor(k/5)]
        assert.equal(id('dynamic').querySelectorAll('circle').length,new Set([0,1,2,m]).size)
        assert.equal(id('dynamic').querySelector('polyline').getAttribute('points').split(' ').length,curves[m].length)
        assert(id('desc').textContent.includes(data.names[m]+' '+fmt(curves[m].at(-1))))

    }
    const state=r.context[k%5===1?k-1:k]
    assert.equal(id('moment').hidden,!state)
    if(state){
        for(let h=0;h<5;h++)for(let v=0;v<3;v++){
            select('speaker',h);select('channel',v)
            assert(id('summary').textContent.includes('input retained '+fmt(state.retained[h][0])))
            const peak=Math.max(.00001,...state.s[h][v].map(Math.abs))
            const coords=Array.from(id('signal').querySelectorAll('polyline'),p=>p.getAttribute('points').split(' ').map(pt=>Number(pt.split(',')[1])))
            assert.deepEqual(coords[0],state.actual[v===1?1:0].map(n=>50-31*n))
            assert.deepEqual(coords[1],state.s[h][v].map(n=>144-31*n/peak))
        }
    }
    for(let s=0;s<4;s++){
        select('sensor',s)
        let total=0
        const terms=r.terms[k][s]
        for(let j=0;j<terms.length;j++){
           total+=terms[j]
           assert.equal(id('steps').children[j].children[2].textContent,fmt(total))
        }
        assert(Math.abs(total-r.p[0][k][s])<.000005)
        ledgers++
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
