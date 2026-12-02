const DAMPING=0.6, MAX_MESSAGE=8, LINEAR_LIMIT=80;
const SEPARATOR=0, END=1, IN_RUN=2, START_RUN=3;
function makeLine(n,offset,stride,blocks){
 const count=blocks.length===1&&blocks[0]===0?0:blocks.length; let span=Math.max(0,count-1);
 for(let j=0;j<count;j++){if(!Number.isSafeInteger(blocks[j])||blocks[j]<=0)throw new RangeError('Invalid clue'); span+=blocks[j];}
 if(span>n)return null; const states=new Uint8Array(span+2); let s=1;
 for(let j=0;j<count;j++){if(j)states[s++]=SEPARATOR; states[s++]=START_RUN; states.fill(IN_RUN,s,s+blocks[j]-1); s+=blocks[j]-1;}
 states[s]=END; return {n,offset,stride,states,end:s,slack:n-span};
}
function logAdd(a,b){if(a<b)return b+Math.log1p(Math.exp(a-b)); if(b===-Infinity)return a; return a+Math.log1p(Math.exp(b-a));}
export class Belief{
 constructor(width,height,clues){this.width=width;this.height=height;this.lines=clues.map((b,i)=>makeLine(i<height?width:height,i<height?i*width:i-height,i<height?1:width,b));
 const n=Math.max(width,height), cells=width*height; this.workPerSweep=0; let mf=0,mp=0;
 for(const l of this.lines){if(!l)continue;const pitch=l.end+2; mf=Math.max(mf,(l.n+1)*pitch);mp=Math.max(mp,pitch);this.workPerSweep+=l.n+2*(l.end*(l.slack+1)-1);}
 this.forward=new Float64Array(mf);this.backA=new Float64Array(mp);this.backB=new Float64Array(mp);this.empty=new Float64Array(n);this.filled=new Float64Array(n);
 this.rowA=new Float64Array(cells);this.colA=new Float64Array(cells);this.rowB=new Float64Array(cells);this.colB=new Float64Array(cells);
 }
 rank(grid,sweeps=4,warm=false,staggered=false){let rows=this.rowA,cols=this.colA,nr=this.rowB,nc=this.colB;if(!warm){rows.fill(0);cols.fill(0);}let feasible=true;
 for(let sw=0;sw<sweeps&&feasible;sw++){for(let i=0;i<this.lines.length;i++){const l=this.lines[i],row=i<this.height,incoming=row?cols:(staggered?nr:rows),out=row?nr:nc,prev=sw===0?null:(row?rows:cols);if(!l||!this.update(l,grid,incoming,out,prev)){feasible=false;break;}}[rows,nr]=[nr,rows];[cols,nc]=[nc,cols];}
 this.rowA=rows;this.colA=cols;this.rowB=nr;this.colB=nc;const result=new Float64Array(grid.length);for(let i=0;i<grid.length;i++)result[i]=grid[i]===0?(feasible?rows[i]+cols[i]:0):(grid[i]===2?Infinity:-Infinity);return result;
 }
 update(l,grid,incoming,outgoing,previous){const {n,offset,stride,states,end,slack}=l,pitch=end+2,span=end-1,logarithmic=n>LINEAR_LIMIT,zero=logarithmic?-Infinity:0,one=logarithmic?0:1;
 for(let i=0,c=offset;i<n;i++,c+=stride){const v=grid[c];if(v){this.empty[i]=v===1?one:zero;this.filled[i]=v===2?one:zero;}else{const o=incoming[c],weak=logarithmic?-Math.abs(o):Math.exp(-Math.abs(o));this.empty[i]=o>0?weak:one;this.filled[i]=o<0?weak:one;}}
 const f=this.forward;f[0]=zero;f[1]=one;f[2]=zero;
 for(let i=0,base=0;i<n;i++,base+=pitch){const lo=1+Math.max(0,i+1-slack),hi=1+Math.min(span,i+1),next=base+pitch,e=this.empty[i],b=this.filled[i];f[next+lo-1]=zero;f[next+hi+1]=zero;for(let s=lo;s<=hi;s++){const wait=states[s]&1?f[base+s]:zero,adv=f[base+s-1],weight=states[s-1]>=IN_RUN?b:e;f[next+s]=logarithmic?logAdd(wait+e,adv+weight):wait*e+adv*weight;}}
 if(f[n*pitch+end]===zero)return false;let after=this.backA,before=this.backB;after[end-1]=zero;after[end]=one;after[end+1]=zero;
 for(let i=n-1,c=offset+(n-1)*stride;i>=0;i--,c-=stride){const lo=1+Math.max(0,i-slack),hi=1+Math.min(span,i),base=i*pitch,e=this.empty[i],b=this.filled[i],unknown=grid[c]===0;let em=zero,bm=zero;before[lo-1]=zero;before[hi+1]=zero;
 for(let s=lo;s<=hi;s++){const pre=f[base+s];if(pre===zero){before[s]=zero;continue;}const step=states[s],es=step&1?after[s]:(step===SEPARATOR?after[s+1]:zero),bs=step>=IN_RUN?after[s+1]:zero;if(logarithmic){before[s]=logAdd(e+es,b+bs);if(unknown){em=logAdd(em,pre+es);bm=logAdd(bm,pre+bs);}}else{before[s]=e*es+b*bs;if(unknown){em+=pre*es;bm+=pre*bs;}}}
 if(unknown){const odds=logarithmic?bm-em:Math.log(bm)-Math.log(em),msg=Math.max(-MAX_MESSAGE,Math.min(MAX_MESSAGE,odds));outgoing[c]=previous===null?msg:0.4*previous[c]+DAMPING*msg;}const swap=after;after=before;before=swap;
 }return true;
 }
}
