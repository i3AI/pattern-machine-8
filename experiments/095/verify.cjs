const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/095/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,95)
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
const data=JSON.parse(id('data').textContent)
assert(id('label').textContent.includes('8202'))
const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['plot',id('plot').querySelector('svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'95.svg'),svg.outerHTML)
 }}
for(const d of [2,4,8]){
 id('mirror').value=d;fire('mirror');assert.equal(+id('d').value,d)
 for(const q of [0,1])for(let j=0;j<3;j++)for(let m=0;m<9;m++){
    id('q').value=q;id('visit').value=j;id('method').value=m;fire('method')
    const v=data.z[d+'-'+q]
    assert.equal(id('stats').rows[m].cells[2].textContent,v.gains[data.names[m]].mean.toFixed(2))
    assert.equal(id('stats').querySelector('.focus th').textContent,data.names[m])
    const ys=[6,0,m].map(i=>v.curves[i][j].map(row=>row[0]))
    const top=Math.ceil(5*Math.max(...ys.flat()))/5
    id('plot').querySelectorAll('polyline').forEach((p,i)=>{
       assert.deepEqual(p.getAttribute('points').split(' ').map(x=>+x.split(',')[1]),ys[i].map(y=>193-166*(y-.2)/(top-.2)))
    })
 }
 for(let k=0;k<20;k++)for(let o=0;o<2;o++){
    id('seed').value=k;id('order').value=o
    const a=data.s[[d,k,o].join('-')]
    for(let i=0;i<21;i++){
        id('when').value=i;report.window.trace()
        assert(id('label').textContent.includes('origin '+a.t[i]+' ·'))
        for(let m=0;m<9;m++){
            const t=id('rows').rows[m],p=a.ex[i][m][0]
            assert.equal(t.cells[3].textContent,p.toFixed(4))
            assert.equal(t.cells[5].textContent,((p-a.target[i])**2).toFixed(4))
        }
    }
    for(const b of [0,127,128,248,255,256,383]){
       id('block').value=b;id('block').dispatchEvent(new report.window.Event('input'))
       const rule=a.code[b]
       const tags=Array.from(id('logic').querySelectorAll('code')).map(c=>c.textContent)
       assert.deepEqual(tags,rule.map(t=>[1,2,4,8].map(v=>t&v?'+':'−').join(' ')))
       let corr=1,trans=1
       rule.forEach((v,j)=>{
         let [a0,b0,c0,d0]=[1,2,4,8].map(m=>(m&v)?1:-1)
         let u=(b0-a0)/2,w=(d0-c0)/2
         if(!j)corr=(c0+d0-a0-b0)/4
         else{
           corr*=((o+Math.floor(b/128))%2&&a.pick[j])?(w-u)/2:(u+w)/2
           trans*=(Math.abs(u)+Math.abs(w))/2
         }
       })
       assert(id('desc').textContent.includes(Math.abs(corr).toFixed(4)+' · flip reaches end '+(100*trans).toFixed(2)+'%'))
    }
 }
}
console.log('95 cards & links, 162 comparison states, 2520 examples, 840 frozen code tests passed')
