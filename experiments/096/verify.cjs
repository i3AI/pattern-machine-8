const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom')
const read=p=>fs.readFileSync(p,'utf8')
const index=new JSDOM(read('index.html')).window.document,base='experiments/096/'
const report=new JSDOM(read(base+'report.html'),{runScripts:'dangerously'})
const doc=report.window.document,id=k=>doc.getElementById(k)
assert.equal(index.querySelectorAll('.entry').length,96)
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
assert(id('label').textContent.includes('6505'))

const fire=k=>id(k).dispatchEvent(new report.window.Event('change'))
if(process.argv[2]){
 for(const [tag,svg] of [['arch',doc.querySelector('.arch svg')],['plot',id('plot').querySelector('svg')],['th',doc.querySelector('.pair svg')],['text',doc.querySelectorAll('.pair svg')[1]]]){
 fs.writeFileSync(path.join(process.argv[2],tag+'96.svg'),svg.outerHTML)
 }}

for(const w of [2,8]){
 id('width2').value=w;fire('width2');assert.equal(+id('width').value,w)
 for(const key of ['far','near','other','ring','text','ink'])for(let j=0;j<3;j++){
    const a=data.z[w][key]
    for(let m=0;m<Object.keys(a.gains).length;m++){
      id('case').value=key;id('visit').value=j;id('method').value=m;fire('method')
      assert.equal(id('stats').rows[m].cells[2].textContent,a.gains[data.names[m]].mean.toFixed(2))
      assert.equal(id('stats').querySelector('.focus th').textContent,data.names[m])
      const v=[6,0,m].map(i=>a.curves[j][i]),lo=Math.min(...v.flat()),hi=Math.max(...v.flat())
      assert.equal(id('plot').querySelectorAll('polyline').length,3)
      id('plot').querySelectorAll('polyline').forEach((p,i)=>{
         assert.deepEqual(p.getAttribute('points').split(' ').map(x=>+x.split(',')[1]),v[i].map(y=>181-154*(y-lo)/(hi-lo||1)))
      })
    }
 }
 for(let k=0;k<12;k++)for(let o=0;o<2;o++){
    id('seed').value=k;id('order').value=o
    const a=data.s[4*k+(w===8?2:0)+o],h=data.r[w].examples[2*k+o]
    for(let i=0;i<42;i++)for(let j=0;j<3;j++){
      id('sample').value=i;id('site').value=j;report.window.replay()
      assert(id('label').textContent.includes('origin '+a.t[i]+' ·'))
      for(let m=0;m<8;m++){
        const t=id('rows').rows[m],p=a.pred[i][j][m]
        assert.equal(t.cells[2].textContent,(m===7?a.ref:a.obs)[i][j].toFixed(3))
        assert.equal(t.cells[3].textContent,p.toFixed(4))
        assert.equal(t.cells[5].textContent,((p-a.y[i][j])**2).toFixed(4))
      }
    }
    for(let i=0;i<9;i++)for(let j=0;j<2;j++){
      id('which').value=i;id('target').value=j;report.window.replay()
      assert(id('origin').textContent.includes('Origin '+h.t[i]+' ·'))
      for(let m=0;m<4;m++){
        const t=id('trials').rows[m],p=h.p[i][m]
        assert.equal(t.cells[1].textContent,p.toFixed(4))
        assert.equal(t.cells[3].textContent,((p-(j?h.alt:h.y)[i])**2).toFixed(4))
      }
    }
 }
}
console.log('96 cards & links, 276 plots, 6048 replay states and 864 swap states checked')
