// The motor-dual solve can return rates of tens of radians/s: its 1e-5
// absolute observation bound is only a few f32 ulps there. Keep product and
// sum residuals through the small solve, rounding only the returned rate.
export const humanoidRates = `
// The reserved result-state word is zero. A storage-fed integer fence keeps
// the backend from reassociating the error-free transforms (WGSL permits it).
var<private> rateZero:u32;
fn rateRound(x:f32)->f32{return bitcast<f32>(bitcast<u32>(x)|rateZero);}
struct Wide { hi:f32, lo:f32 }
struct Wide3 { x:Wide, y:Wide, z:Wide }
fn wide(x:f32)->Wide{return Wide(x,0.0);}
fn wideSum(a:f32,b:f32)->Wide{
 let s=rateRound(a+b);let v=rateRound(s-a);
 return Wide(s,rateRound(a-rateRound(s-v))+rateRound(b-v));
}
fn wideAdd(a:Wide,b:Wide)->Wide{
 let s=wideSum(a.hi,b.hi);return wideSum(s.hi,s.lo+(a.lo+b.lo));
}
fn wideNeg(a:Wide)->Wide{return Wide(-a.hi,-a.lo);}
fn wideSub(a:Wide,b:Wide)->Wide{return wideAdd(a,wideNeg(b));}
fn wideMul(a:Wide,b:Wide)->Wide{
 let p=rateRound(a.hi*b.hi);return wideSum(p,fma(a.hi,b.hi,-p)+(a.hi*b.lo+a.lo*b.hi));
}
fn wideDiv(a:Wide,b:Wide)->f32{
 let q=a.hi/b.hi;let r=wideSub(a,wideMul(b,wide(q)));
 return q+(r.hi+r.lo)/b.hi;
}
fn wide3(v:vec3f)->Wide3{return Wide3(wide(v.x),wide(v.y),wide(v.z));}
fn wide3Sub(a:Wide3,b:Wide3)->Wide3{return Wide3(wideSub(a.x,b.x),wideSub(a.y,b.y),wideSub(a.z,b.z));}
fn wideCross(a:Wide3,b:Wide3)->Wide3{return Wide3(
 wideSub(wideMul(a.y,b.z),wideMul(a.z,b.y)),
 wideSub(wideMul(a.z,b.x),wideMul(a.x,b.z)),
 wideSub(wideMul(a.x,b.y),wideMul(a.y,b.x)));}
fn wideDot(a:Wide3,b:Wide3)->Wide{return wideAdd(wideAdd(wideMul(a.x,b.x),wideMul(a.y,b.y)),wideMul(a.z,b.z));}
fn wideRotate(q:vec4f,v:Wide3)->Wide3{
 let x=wide(q.x);let y=wide(q.y);let z=wide(q.z);let w=wide(q.w);
 let two=wide(2.0);let one=wide(1.0);
 let row0=Wide3(wideSub(one,wideMul(two,wideAdd(wideMul(y,y),wideMul(z,z)))),wideMul(two,wideSub(wideMul(x,y),wideMul(z,w))),wideMul(two,wideAdd(wideMul(x,z),wideMul(y,w))));
 let row1=Wide3(wideMul(two,wideAdd(wideMul(x,y),wideMul(z,w))),wideSub(one,wideMul(two,wideAdd(wideMul(x,x),wideMul(z,z)))),wideMul(two,wideSub(wideMul(y,z),wideMul(x,w))));
 let row2=Wide3(wideMul(two,wideSub(wideMul(x,z),wideMul(y,w))),wideMul(two,wideAdd(wideMul(y,z),wideMul(x,w))),wideSub(one,wideMul(two,wideAdd(wideMul(x,x),wideMul(y,y)))));
 return Wide3(wideDot(row0,v),wideDot(row1,v),wideDot(row2,v));
}
// The middle axis is sign * unit(first x last); its scale cancels from
// the first/last duals. No rounded normalization enters their denominator.
fn wideRates(a:Wide3,b:Wide3,omega:Wide3,sign:f32)->vec3f{
 let n=wideCross(a,b);let det=wideDot(n,n);
 let first=wideDiv(wideDot(omega,wideCross(b,n)),det);
 let last=wideDiv(wideDot(omega,wideCross(n,a)),det);
 let middle=sign*wideDiv(wideDot(omega,n),wide(sqrt(det.hi+det.lo)));
 return vec3f(first,middle,last);
}
`;
