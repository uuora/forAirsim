// Run from project root. Numerical translational relaxation, not a flight plan.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const dir = 'reports/g4_retiming_20261221/attitude_holdout_v1'
const V = 1.6, A = 1.5
function solve(segments, n) {
  const ds = [], curvature = [0], b = [0], upper = []
  let prev, length = 0
  for (const {coefficients:c} of segments) {
    // Bound |p''| by the power coefficient triangle inequality on [0,1].
    const M=c.reduce((s,r,i)=>s+i*(i-1)*Math.hypot(...r),0)
    for (let j=0; j<=n; j++) {
      const u=j/n, p=[], v=[], a=[]
      for (let k=0;k<3;k++) {
        let x=0,y=0,z=0
        for(let i=c.length-1;i>=0;i--) {
          z=z*u+2*y
          y=y*u+x
          x=x*u+c[i][k]
        }
        p.push(x); v.push(y); a.push(z)
      }
      const dist=prev ? Math.hypot(...p.map((x,i)=>x-prev[i])) : 0
      prev=p
      if (!j) { assert(dist<1e-7); continue }
      if (dist<1e-13) continue
      length+=dist
      ds.push(dist)
      // Deviation of p' from its interval mean is at most M/(2n).
      upper.push(dist+M/(2*n*n))
      const [x,y,z]=v, [l,m,h]=a
      const k=j===n ? 0 : Math.hypot(y*h-z*m,z*l-x*h,x*m-y*l)/Math.hypot(...v)**3
      curvature.push(k)
      b.push(Math.min(V*V,A/k))
    }
  }
  b[ds.length]=0
  const cap=b.slice()
  for(let i=0;i<ds.length;i++) cap[i+1]=Math.min(cap[i+1],cap[i]+2*A*upper[i])
  for(let i=ds.length-1;i>=0;i--) cap[i]=Math.min(cap[i],cap[i+1]+2*A*upper[i])
  // Integrate from the slower endpoint over at least the chord distance.
  const lower=ds.reduce((t,d,i)=>{
    const q=Math.min(cap[i],cap[i+1])
    return t+Math.max(d/V,2*d/(Math.sqrt(q)+Math.sqrt(q+2*A*d)))
  },0)
  // b=v^2. Integrate db/ds=2 sqrt(A^2-(k b)^2) in both directions.
  function step(i,j,d) {
    const normal=b[i]*curvature[i]
    b[j]=Math.min(b[j],b[i]+2*d*Math.sqrt(Math.max(0,A*A-normal*normal)))
  }
  for(let i=0;i<ds.length;i++) step(i,i+1,ds[i])
  for(let i=ds.length-1;i>=0;i--) step(i+1,i,ds[i])
  const time=ds.reduce((t,d,i)=>t+2*d/(Math.sqrt(b[i])+Math.sqrt(b[i+1])),0)
  assert(time>=length/V && Number.isFinite(time))
  return {length,time,lower}
}
assert(Math.abs(solve([{coefficients:[[0,0,0],[8,0,0]]}],2000).time-(8/V+V/A))<1e-5)
const rows=['route,length_m,g2_s,relaxed_s,gap_s,gap_pct,grid_delta_ms,best_checked_arm,best_saved_s,lower_s,ceiling_pct,uniform_ceiling_pct']
for(const file of fs.readdirSync(dir).filter(f=>/^fresh-.*\.json$/.test(f)).sort()) {
  const refs=JSON.parse(fs.readFileSync(dir+'/'+file)).references
  const g=refs.g2, s=g.plan.timed_segments, t=g.duration_s
  assert(g.checks.passed && Math.abs(s.reduce((a,r)=>a+r.duration_s,0)-t)<1e-7)
  const {length,time,lower}=solve(s,1024)
  const model=g.plan.toppquad
  assert(model.velocity_limit_mps===V && model.acceleration_limit_mps2===A)
  assert(lower<=time)
  const uniform=100*(1-Math.max(g.checks.peak_speed_mps/V,Math.sqrt(g.checks.peak_acceleration_mps2/A)))
  const best=Object.keys(refs).filter(k=>refs[k].checks.passed && k!=='g0')
    .sort((a,b)=>refs[a].duration_s-refs[b].duration_s)[0]
  assert(time<=refs[best].duration_s)
  rows.push([file.slice(0,-5),length,t,time,t-time,100*(1-time/t),
    1000*Math.abs(time-solve(s,512).time),best,t-refs[best].duration_s,lower,100*(1-lower/t),uniform]
    .map(x=>typeof x==='number'?x.toFixed(5):x).join(','))
}
assert.equal(rows.length,10)
console.log(rows.join('\n'))
fs.writeFileSync('docs/TOPPQuad_20261221/g2_headroom.csv',rows.join('\n')+'\n')
