"use strict";
const vec=(n,f=()=>0)=>Array.from({length:n},(_,i)=>f(i))
const mat=(r,c,f)=>vec(r,i=>vec(c,j=>f(i,j)))
const eye=n=>mat(n,n,(i,j)=>+(i===j))
const dot=(x,y)=>x.reduce((a,v,i)=>a+v*y[i],0)
const mv=(q,x)=>q.map(r=>dot(r,x))
const tr=q=>mat(q[0].length,q.length,(i,j)=>q[j][i])
const mm=(a,b)=>{const t=tr(b);return a.map(r=>mv(t,r))}
const add=(a,b,s=1)=>a.map((x,i)=>x+s*b[i])
const plus=(a,b,s=1)=>a.map((r,j)=>add(r,b[j],s))
const maxerr=(a,b)=>Math.max(...plus(a,b,-1).flat().map(Math.abs))
function solve(A,B){
 const n=A.length,m=B[0].length,w=A.map((r,i)=>r.concat(B[i]))
 for(let j=0;j<n;j++){
    let p=j
    for(let i=j+1;i<n;i++)if(Math.abs(w[i][j])>Math.abs(w[p][j]))p=i
    if(!(Math.abs(w[p][j])>1e-13))throw Error("Singular pivot")
    ;[w[j],w[p]]=[w[p],w[j]]
    const v=w[j][j]
    for(let k=j;k<n+m;k++)w[j][k]/=v
    for(let i=0;i<n;i++)if(i!==j){
       const v=w[i][j]
       for(let k=j;k<n+m;k++)w[i][k]-=v*w[j][k]
    }
 }
 return w.map(r=>r.slice(n))
}
const spin=(Q,S,step)=>solve(plus(eye(Q.length),S,-step/2),mm(plus(eye(Q.length),S,step/2),Q))
const skew=(v,e)=>mat(v.length,v.length,(i,j)=>e[i]*v[j]-v[i]*e[j])
function issue(q,a,b,x,h){
 const v=mv(q,[x,...h])
 return {v,h:v.slice(1),p:a*v[0]+b}
}
function credit(q,a,y,rec,down){
 const r=y-rec.p,e=[a*r,...down]
 return {h:mv(tr(q),e).slice(1),g:skew(rec.v,e),da:r*rec.v[0],db:r}
}
function chain(units,h){
 const rec=[]
 let loss=0
 for(const {q,a,b,x,y} of units){
   let s=issue(q,a,b,x,h)
   rec.push(s)
   loss+=(s.p-y)**2/2
   h=s.h
 }
 return {rec,loss,h}
}
function reverse(units,rec){
 let down=vec(rec[0].h.length)
 const updates=[]
 for(let i=units.length-1;i>=0;i--){
   const {q,a,y}=units[i]
   let m=credit(q,a,y,rec[i],down)
   updates.unshift(m)
   down=m.h
 }
 return {down,updates}
}
function certificate(units){
 let w=units[0].q.length-1,P=eye(w)
 const R=[]
 for(const {q} of units){
    const J=mm(q.map(r=>r.slice(1)),P)
    R.push(J[0]); P=J.slice(1)
 }
 return {P,R,error:maxerr(plus(mm(tr(P),P),mm(tr(R),R)),eye(w))}
}

function check(){
 let state=96
 const ran=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/2147483648-1}
 const eps=1e-5
 let conservation=0,transpose=0,ortho=0,rotation=0,paths=0,directions=0,maps=0,forward=0
 function unit(w){
   const M=mat(w+1,w+1,ran),q=spin(eye(w+1),plus(M,tr(M),-1),.6)
   return {q,a:ran(),b:ran(),x:ran(),y:ran()}
 }
 for(const w of [1,2,4,8,16])for(const L of [1,2,4,8,16])for(let k=0;k<4;k++){
   const units=vec(L,()=>unit(w)),h=vec(w,ran),step=vec(w,ran)
   const c=certificate(units),{rec,h:out}=chain(units,h),{down,updates}=reverse(units,rec)
   conservation=Math.max(conservation,c.error)
   const alt=chain(units,add(h,step))
   const outErr=add(add(alt.h,out,-1),mv(c.P,step),-1)
   const readErr=add(rec.map((s,i)=>alt.rec[i].v[0]-s.v[0]),mv(c.R,step),-1)
   forward=Math.max(forward,...outErr.concat(readErr).map(Math.abs))
   const copy=t=>chain(units,add(h,step,t)).loss
   transpose=Math.max(transpose,Math.abs(dot(down,step)+(copy(eps)-copy(-eps))/(2*eps)))
   directions++
   for(let i=0;i<L;i++){
      const g=updates[i].g
      const q=units[i].q
      const moved=spin(q,g,.03)
      ortho=Math.max(ortho,maxerr(mm(moved,tr(moved)),eye(w+1)))
      const m=mat(w+1,w+1,ran),s=plus(m,tr(m),-1)
      function offset(t){
         const u=units.slice()
         u[i]={...u[i],q:spin(q,s,t)}
         return chain(u,h).loss
      }
      const predicted=dot(g.flat(),s.flat())/2
      rotation=Math.max(rotation,Math.abs(predicted+(offset(eps)-offset(-eps))/(2*eps)))
      maps++
   }
   paths++
 }
 if(!(conservation<1e-12 && ortho<1e-12 && forward<1e-12 && transpose<1e-7 && rotation<1e-6))throw Error(JSON.stringify({conservation,transpose,rotation,forward,ortho}))
 return {paths,directions,maps,conservation,transpose,ortho,rotation,forward}
}

console.log(check())
