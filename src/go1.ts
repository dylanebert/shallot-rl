import { BODY_LAYOUT, GO1_HOME, Go1Batch, go1Model } from "@dylanebert/shallot-gpu-physics";
import * as d from "typegpu/data";
import { GO1_HISTORY_LAYOUT as H, GO1_RESULT_LAYOUT as R } from "./go1-layout";
import { GO1_TASK as task } from "./go1-task";
import { humanoidRates } from "./humanoid-rates";
import type { Task } from "./task";

const Result = d.struct({
    observation: d.arrayOf(d.f32, R.observations),
    finalObservation: d.arrayOf(d.f32, R.observations),
    reward: d.f32,
    terminated: d.u32,
    truncated: d.u32,
    steps: d.u32,
    state: d.u32,
    valueObservation: d.arrayOf(d.f32, R.valueObservations),
    finalValueObservation: d.arrayOf(d.f32, R.valueObservations),
    rewardTerms: d.arrayOf(d.f32, R.rewardTerms),
});
const model = go1Model();
const scalar = (x: number) => x.toExponential(12);
const vector = (xs: readonly number[]) => `vec${xs.length}f(${xs.map(scalar).join(",")})`;
const home = `array<f32,12>(${GO1_HOME.map(scalar).join(",")})`;
const offset = (b: number) => vector(model[b - 1].center);
const lever = (b: number, site: readonly number[]) =>
    site.map((x, i) => x - model[b - 1].center[i]);
const imuLever = lever(1, task.imuSite);
const { reward } = task;
const f = (x: number) => (Number.isInteger(x) ? `${x}.0` : `${x}`);
const tuple = (xs: readonly number[]) => xs.join(",");
const commandRange = tuple(task.command.range);
const jointLimits = (side: 0 | 1) => tuple(model.slice(1, 4).map((b) => b.hinge!.range[side]));
const weight = (w: number, expr: string, grouped = false) => {
    if (w === 1) return expr;
    const operand = grouped ? `(${expr})` : expr;
    return w === -1 ? `-${operand}` : `${f(w)}*${operand}`;
};
const wideConstant = (x: number) => `Wide(${scalar(Math.fround(x))},${scalar(x - Math.fround(x))})`;
const wideLiteral = (xs: readonly number[]) => `Wide3(${xs.map(wideConstant).join(",")})`;
const atanPolynomial = Array.from({ length: 8 }, (_, i) => 2 * i + 3).reduceRight(
    (p, n) => `wideAdd(${wideConstant((n % 4 === 1 ? 1 : -1) / n)},wideMul(t,${p}))`,
    "wide(0.0)",
);
// random() draws from a finite 24-bit lattice. For each positive wait,
// find the first draw that rounds to at least that many steps in float64.
// Integer comparisons then make the same decision on every shader backend.
const drawRange = 2 ** 24;
const roundedWait = (draw: number) =>
    Math.round(-task.command.meanWaitSteps * Math.log1p(-draw / drawRange));
const waitThresholds = Uint32Array.from({ length: roundedWait(drawRange - 1) }, (_, i) => {
    let lo = 0;
    let hi = drawRange;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (roundedWait(mid) <= i) lo = mid + 1;
        else hi = mid;
    }
    return lo;
});
const shader = /* wgsl */ `
struct History {
    rng: u32, wait: u32, steps: u32, fresh: u32,
    command: vec3f, previousVelocity: vec3f, previousResidual: vec3f,
    action: array<f32,12>, force: array<f32,12>,
    contact: vec4f, air: vec4f, peak: vec4f,
}
@group(0) @binding(0) var<storage,read> bodies: array<vec4f>;
@group(0) @binding(1) var<storage,read> actions: array<f32>;
@group(0) @binding(2) var<storage,read_write> results: array<u32>;
@group(0) @binding(3) var<storage,read_write> mask: array<u32>;
@group(0) @binding(4) var<storage,read_write> resetStates: array<vec4f>;
@group(0) @binding(5) var<storage,read_write> targets: array<f32>;
@group(0) @binding(6) var<storage,read_write> history: array<History>;
@group(0) @binding(7) var<uniform> seed: u32;
@group(0) @binding(8) var<storage,read_write> firstObservation: array<u32>;
@group(0) @binding(9) var<storage,read> waitThresholds: array<u32>;
var<private> world: u32;
var<private> h: History;
${humanoidRates}
fn hash(input:u32)->u32 {
    var x=input; x=(x^(x>>16u))*0x7feb352du; x=(x^(x>>15u))*0x846ca68bu; return x^(x>>16u);
}
fn sample24()->u32 {
    h.rng+=0x9e3779b9u;
    return hash(h.rng)>>8u;
}
fn random()->f32 {return f32(sample24())*0x1p-24;}
fn signed()->f32 {return 2.0*random()-1.0;}
fn waitFor(draw:u32)->u32 {
    var lo=0u;
    var hi=arrayLength(&waitThresholds);
    while(lo<hi){
        let mid=(lo+hi)>>1u;
        if(waitThresholds[mid]<=draw){lo=mid+1u;}else{hi=mid;}
    }
    return lo;
}
fn qi(q:vec4f)->vec4f{return vec4f(-q.xyz,q.w);}
fn qm(a:vec4f,b:vec4f)->vec4f{return vec4f(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));}
fn rot(q:vec4f,v:vec3f)->vec3f{return v+2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
fn zup(v:vec3f)->vec3f{return vec3f(v.x,-v.z,v.y);}
fn body(b:u32,l:u32)->vec4f{return bodies[(world*14u+b)*${BODY_LAYOUT.stride / 4}u+l];}
fn q(b:u32)->vec4f{return body(b,1u);}
fn omega(b:u32)->vec3f{return body(b,3u).xyz;}
fn pointVelocity(b:u32, lever:vec3f)->vec3f{return body(b,2u).xyz+cross(omega(b),rot(q(b),lever));}
const imu=vec3f(${tuple(task.imuSite)})-${offset(1)};
fn add3(a:Wide3,b:Wide3)->Wide3{return Wide3(wideAdd(a.x,b.x),wideAdd(a.y,b.y),wideAdd(a.z,b.z));}
fn scale3(a:Wide3,s:f32)->Wide3{return Wide3(wideMul(a.x,wide(s)),wideMul(a.y,wide(s)),wideMul(a.z,wide(s)));}
fn hi3(a:Wide3)->vec3f{return vec3f(a.x.hi,a.y.hi,a.z.hi);}
fn lo3(a:Wide3)->vec3f{return vec3f(a.x.lo,a.y.lo,a.z.lo);}
fn imuVelocity()->Wide3{
    let lever=wideRotate(q(1u),${wideLiteral(imuLever)});
    return add3(wide3(body(1u,2u).xyz),wideCross(wide3(omega(1u)),lever));
}
fn ratio(a:Wide,b:Wide)->Wide {
    let high=a.hi/b.hi;
    let residual=wideSub(a,wideMul(b,wide(high)));
    return wideSum(high,(residual.hi+residual.lo)/b.hi);
}
fn wideAbs(x:Wide)->Wide {if(x.hi<0.0){return wideNeg(x);}return x;}
// atan on [0,1] reduced to [-tan(pi/8),tan(pi/8)]. Preserve the
// residual through the drive gain; even a rounded angle can exceed 1e-5 N m.
fn smallAtan(x:Wide)->Wide {
    let t=wideMul(x,x);
    return wideAdd(x,wideMul(wideMul(x,t),${atanPolynomial}));
}
fn halfAngle(z:Wide,w:Wide)->Wide {
    let a=wideAbs(z);let b=wideAbs(w);
    if(max(a.hi,b.hi)==0.0){return wide(0.0);}
    let flip=a.hi>b.hi;
    var r=wide(0.0);
    if(flip){r=ratio(b,a);}else{r=ratio(a,b);}
    var theta=wide(0.0);
    if(r.hi>0.41421356){
        theta=wideAdd(${wideConstant(Math.PI / 4)},smallAtan(ratio(wideSub(r,wide(1.0)),wideAdd(r,wide(1.0)))));
    }else{theta=smallAtan(r);}
    if(flip){theta=wideSub(${wideConstant(Math.PI / 2)},theta);}
    if((z.hi<0.0)!=(w.hi<0.0)){theta=wideNeg(theta);}
    return theta;
}
fn hingeAngle(b:u32,p:u32,axis:vec3f,mid:f32)->Wide {
    let a=q(p); let c=q(b); let av=wide3(a.xyz); let cv=wide3(c.xyz);
    let z=wideAdd(wideSub(wideMul(wide(a.w),wideDot(cv,wide3(axis))),wideMul(wide(c.w),wideDot(av,wide3(axis)))),wideDot(wideCross(cv,av),wide3(axis)));
    let w=wideAdd(wideMul(wide(a.w),wide(c.w)),wideDot(av,cv));
    var angle=wideMul(wide(2.0),halfAngle(z,w));
    // Same unwrapped coordinate as the pinned port's limit-centered hinge.
    if(angle.hi-mid>3.14159265358979){angle=wideSub(angle,${wideConstant(2 * Math.PI)});}
    if(angle.hi-mid< -3.14159265358979){angle=wideAdd(angle,${wideConstant(2 * Math.PI)});}
    return angle;
}
fn joint(b:u32,p:u32,axis:vec3f,mid:f32)->vec2f {
    let angle=hingeAngle(b,p,axis,mid);
    let rate=wideDot(wideRotate(q(p),wide3(axis)),wide3Sub(wide3(omega(b)),wide3(omega(p))));
    return vec2f(angle.hi+angle.lo,rate.hi+rate.lo);
}
fn joints()->array<vec2f,12>{return array<vec2f,12>(${model
    .slice(1)
    .map(
        (b, i) =>
            `joint(${i + 2}u,${b.parent + 1}u,${vector(b.hinge!.axis)},${scalar(b.midpoint)})`,
    )
    .join(",")});}
fn resetWorld(){
    let translation=vec3f(${f(task.reset.translation)}*signed(),0.0,${f(task.reset.translation)}*signed());
    let half=${f(task.reset.halfYaw)}*signed(); let yaw=vec4f(0,sin(half),0,cos(half));
    let linear=${f(task.reset.linearVelocity)}*vec3f(signed(),signed(),signed());
    let spin=rot(qm(yaw,${vector(model[0].rotation)}),${f(task.reset.angularVelocity)}*vec3f(signed(),signed(),signed()));
    var clean:History;
    clean.rng=h.rng;
    h=clean;
    h.fresh=1u;
    let waitDraw=sample24();
    h.command=vec3f(${commandRange})*vec3f(signed(),signed(),signed());
    let base=world*52u;
    ${model
        .map(
            (b, i) => `{
        let position=translation+rot(yaw,${vector(b.position)});
        let rotation=qm(yaw,${vector(b.rotation)});
        let center=position+rot(rotation,${vector(b.center)});
        let velocity=linear+cross(spin,center-vec3f(translation.x,${f(task.reset.pivotHeight)},translation.z));
        resetStates[base+${i * 4}u]=vec4f(position,0);
        resetStates[base+${i * 4 + 1}u]=rotation;
        resetStates[base+${i * 4 + 2}u]=vec4f(velocity,0);
        resetStates[base+${i * 4 + 3}u]=vec4f(spin,0);
    }`,
        )
        .join("\n")}
    h.wait=waitFor(waitDraw);
    mask[world]=1u;
}
@compute @workgroup_size(64) fn initialize(@builtin(global_invocation_id) id:vec3u){
    world=id.x; if(world>=arrayLength(&mask)){return;}
    h.rng=hash(seed^hash(world)); resetWorld(); history[world]=h;
    for(var i=0u;i<${R.stride}u;i++){results[world*${R.stride}u+i]=0u;}
}
@compute @workgroup_size(64) fn control(@builtin(global_invocation_id) id:vec3u){
    world=id.x; if(world>=arrayLength(&mask)){return;} h=history[world];
    rateZero=results[world*${R.stride}u+${R.state}u];
    let home=${home};
    ${model
        .slice(1)
        .map((b, i) => {
            const { range, maxForce } = b.hinge!;
            return `{
        let goal=home[${i}]+${f(task.actionScale)}*actions[world*12u+${i}u]; targets[world*12u+${i}u]=goal;
        // Record the position drive held by Go1Batch, not the total couple
        // (which also includes damping and friction).
        let command=clamp(goal,${scalar(range[0])},${scalar(range[1])});
        let angle=hingeAngle(${i + 2}u,${b.parent + 1}u,${vector(b.hinge!.axis)},${scalar(b.midpoint)});
        let force=wideMul(wide(${f(task.driveGain)}),wideSub(wide(command),angle));
        h.force[${i}]=clamp(force.hi+force.lo,-${scalar(maxForce)},${scalar(maxForce)});
    }`;
        })
        .join("\n")}
    history[world]=h;
}
fn put(i:u32,x:f32){results[world*${R.stride}u+i]=bitcast<u32>(x);}
fn observe(terminal:bool, j:array<vec2f,12>, feet:array<vec3f,4>){
    let torso=q(1u); let gyro=rot(qi(torso),omega(1u));
    let gravity=rot(qi(torso),vec3f(0,-1,0));
    let velocity=imuVelocity();
    let local=rot(qi(torso),hi3(velocity));
    let pv=h.previousVelocity;let r=h.previousResidual;
    let previous=Wide3(Wide(pv.x,r.x),Wide(pv.y,r.y),Wide(pv.z,r.z));
    var specific=Wide3(wide(0.0),${wideConstant(task.gravity)},wide(0.0));
    if(h.fresh==0u){specific=add3(specific,scale3(wide3Sub(velocity,previous),${f(task.controlHz)}));}
    let acceleration=hi3(wideRotate(qi(torso),specific));
    h.previousVelocity=hi3(velocity);h.previousResidual=lo3(velocity);
    let spin=zup(omega(1u)); let home=${home};
    var clean:array<f32,33>;
    var value:array<f32,${R.valueObservations}>;
    var policy:array<f32,${R.observations}>;
    for(var k=0u;k<3u;k++){
        clean[k]=local[k]; clean[3u+k]=gyro[k]; clean[6u+k]=gravity[k];
        value[48u+k]=gyro[k]; value[51u+k]=acceleration[k]; value[54u+k]=gravity[k];
        value[57u+k]=local[k]; value[60u+k]=spin[k]; policy[45u+k]=h.command[k];
    }
    for(var k=0u;k<12u;k++){
        clean[9u+k]=j[k].x-home[k]; clean[21u+k]=j[k].y;
        value[63u+k]=clean[9u+k]; value[75u+k]=clean[21u+k]; value[87u+k]=h.force[k];
        value[103u+k]=feet[k/3u][k%3u]; policy[33u+k]=h.action[k];
    }
    for(var k=0u;k<4u;k++){value[99u+k]=h.contact[k];value[115u+k]=h.air[k];}
    for(var k=0u;k<33u;k++){
        let scale=select(select(select(select(${f(task.observationNoise.jointRate)},${f(task.observationNoise.jointAngle)},k<21u),${f(task.observationNoise.gravity)},k<9u),${f(task.observationNoise.gyro)},k<6u),${f(task.observationNoise.linear)},k<3u);
        policy[k]=clean[k]+scale*signed();
    }
    let p=select(${R.observation}u,${R.finalObservation}u,terminal);let v=select(${R.valueObservation}u,${R.finalValueObservation}u,terminal);
    for(var k=0u;k<${R.observations}u;k++){put(p+k,policy[k]);value[k]=policy[k];}
    for(var k=0u;k<${R.valueObservations}u;k++){put(v+k,value[k]);}
}
${task.footBodies
    .map((b, i) => `const foot${i}=vec3f(${tuple(task.footSite)})-${offset(b)};`)
    .join("\n")}
fn footVelocities()->array<vec3f,4>{ return array<vec3f,4>(${task.footBodies.map((b, i) => `zup(pointVelocity(${b}u,foot${i}))`).join(",")}); }
fn footPosition(b:u32,lever:Wide3)->Wide3{return add3(wide3(body(b,0u).xyz),wideRotate(q(b),lever));}
fn outside(x:Wide,lo:f32,hi:f32)->Wide {
    if(x.hi<lo || (x.hi==lo && x.lo<0.0)){return wideSub(wide(lo),x);}
    if(x.hi>hi || (x.hi==hi && x.lo>0.0)){return wideSub(x,wide(hi));}
    return wide(0.0);
}
fn touching(site:Wide3)->bool {
    // Use overlap rather than a Box3D speculative manifold. Keep the pose
    // residual through this discrete test: a rounded height can flip contact.
    let excess=Wide3(outside(site.x,-${f(task.floor.halfExtent)},${f(task.floor.halfExtent)}),outside(site.y,${f(task.floor.bottom)},${f(task.floor.top)}),outside(site.z,-${f(task.floor.halfExtent)},${f(task.floor.halfExtent)}));
    let radius=${wideConstant(task.footRadius)};
    let delta=wideSub(wideDot(excess,excess),wideMul(radius,radius));
    return delta.hi+delta.lo<=0.0;
}
@compute @workgroup_size(64) fn transition(@builtin(global_invocation_id) id:vec3u){
    world=id.x; if(world>=arrayLength(&mask)){return;} h=history[world];
    rateZero=results[world*${R.stride}u+${R.state}u];
    let j=joints(); let feet=footVelocities();
    ${task.footBodies.map((b, i) => `let site${i}=footPosition(${b}u,${wideLiteral(lever(b, task.footSite))});`).join("\n")}
    let heights=vec4f(site0.y.hi,site1.y.hi,site2.y.hi,site3.y.hi);
    let contacts=vec4<bool>(touching(site0),touching(site1),touching(site2),touching(site3));
    let first=(h.air>vec4f(0)) & (contacts | (h.contact>vec4f(0)));
    h.air+=vec4f(1.0/${f(task.controlHz)}); h.peak=max(h.peak,heights);
    // Playground observes the old command, action and contact before updating them.
    observe(true,j,feet);
    h.fresh=0u;
    for(var i=0u;i<${R.observations}u;i++){results[world*${R.stride}u+i]=results[world*${R.stride}u+${R.finalObservation}u+i];}
    for(var i=0u;i<${R.valueObservations}u;i++){results[world*${R.stride}u+${R.valueObservation}u+i]=results[world*${R.stride}u+${R.finalValueObservation}u+i];}
    let torso=q(1u); let up=zup(rot(torso,vec3f(0,0,1)));
    let vel=zup(pointVelocity(1u,imu)); let local=rot(qi(torso),pointVelocity(1u,imu));
    let spin=zup(omega(1u)); let gyro=rot(qi(torso),omega(1u));
    let done=up.z<0.0; let moving=length(h.command)>${f(reward.commandThreshold)};
    let delta=h.command.xy-local.xy;
    var r:array<f32,${R.rewardTerms}>;
    r[0]=${weight(reward.weights.linearTracking, `exp(-dot(delta,delta)/${f(reward.trackingSigma)})`)};
    r[1]=${weight(reward.weights.yawTracking, `exp(-pow(abs(h.command.z-gyro.z),2.0)/${f(reward.trackingSigma)})`)};
    r[2]=${weight(reward.weights.verticalVelocity, "vel.z*vel.z")}; r[3]=${weight(reward.weights.horizontalSpin, "dot(spin.xy,spin.xy)")}; r[4]=${weight(reward.weights.tilt, "dot(up.xy,up.xy)")};
    r[6]=${weight(reward.weights.fall, "f32(done)")};
    let home=${home}; var forceSq=0.0; var forceAbs=0.0; var pose=0.0;
    let lower=vec3f(${jointLimits(0)})*${f(reward.softLimitFactor)};
    let upper=vec3f(${jointLimits(1)})*${f(reward.softLimitFactor)};
    for(var i=0u;i<12u;i++){
        let error=j[i].x-home[i]; let a=actions[world*12u+i];
        r[5]-=${weight(-reward.weights.standStill, `select(0.0,abs(error),length(h.command)<${f(reward.commandThreshold)})`)};
        pose+=error*error*select(1.0,${f(reward.kneePoseFactor)},i%3u==2u);
        forceSq+=h.force[i]*h.force[i]; forceAbs+=abs(h.force[i]);
        let change=a-h.action[i]; r[9]-=${f(-reward.weights.actionRate)}*change*change;
        r[10]-=${f(-reward.weights.power)}*abs(j[i].y*h.force[i]);
        r[15]-=${weight(-reward.weights.limits, "max(0.0,lower[i%3u]-j[i].x)+max(0.0,j[i].x-upper[i%3u])", true)};
        h.action[i]=a;
    }
    r[7]=${weight(reward.weights.pose, "exp(-pose)")}; r[8]=${weight(reward.weights.force, "(sqrt(forceSq)+forceAbs)")};
    for(var k=0u;k<4u;k++){
        let speedSq=dot(feet[k].xy,feet[k].xy);
        if(moving&&contacts[k]){r[11]-=${f(-reward.weights.slip)}*speedSq;}
        r[12]-=${f(-reward.weights.clearance)}*abs(heights[k]-${f(reward.swingHeight)})*sqrt(sqrt(speedSq));
        if(moving&&first[k]){
            let error=h.peak[k]/${f(reward.swingHeight)}-1.0; r[13]-=${f(-reward.weights.swing)}*error*error;
            r[14]+=${f(reward.weights.air)}*(h.air[k]-${f(reward.airTime)});
        }
        h.contact[k]=f32(contacts[k]);
        if(contacts[k]){h.air[k]=0.0;h.peak[k]=0.0;}
    }
    var reward=0.0;
    for(var i=0u;i<${R.rewardTerms}u;i++){let term=r[i]*${f(reward.dt)};put(${R.terms}u+i,term);reward+=term;}
    put(${R.reward}u,clamp(reward,0.0,${f(reward.cap)}));
    h.steps++; let truncated=h.steps>=${task.episodeSteps}u&&!done;
    results[world*${R.stride}u+${R.terminated}u]=u32(done); results[world*${R.stride}u+${R.truncated}u]=u32(truncated);
    results[world*${R.stride}u+${R.steps}u]=h.steps;
    let due=h.wait<=1u;
    if(due){
        var candidate=vec3f(${commandRange})*vec3f(signed(),signed(),signed());
        candidate=select(vec3f(0),candidate,vec3f(random(),random(),random())<vec3f(${tuple(task.command.nonzeroProbability)}));
        h.command=select(h.command,candidate,vec3f(random(),random(),random())<vec3f(${f(task.command.replaceProbability)}));
    }
    if(done||due){h.wait=waitFor(sample24());}else{h.wait--;}
    // Brax's default wrapper restores data and obs only, not task info.
    mask[world]=u32(done||truncated);
    if(mask[world]!=0u){
        h.steps=0u;
        h.fresh=1u;
        for(var i=0u;i<${R.observations}u;i++){results[world*${R.stride}u+i]=firstObservation[world*${R.observations + R.valueObservations}u+i];}
        for(var i=0u;i<${R.valueObservations}u;i++){results[world*${R.stride}u+${R.valueObservation}u+i]=firstObservation[world*${R.observations + R.valueObservations}u+${R.observations}u+i];}
    }
    history[world]=h;
}
@compute @workgroup_size(64) fn cacheFirstObservation(@builtin(global_invocation_id) id:vec3u){
    world=id.x; if(world>=arrayLength(&mask)||mask[world]==0u){return;}
    rateZero=results[world*${R.stride}u+${R.state}u];
    h=history[world]; observe(false,joints(),footVelocities()); history[world]=h;
    for(var i=0u;i<${R.observations}u;i++){firstObservation[world*${R.observations + R.valueObservations}u+i]=results[world*${R.stride}u+i];}
    for(var i=0u;i<${R.valueObservations}u;i++){firstObservation[world*${R.observations + R.valueObservations}u+${R.observations}u+i]=results[world*${R.stride}u+${R.valueObservation}u+i];}
}
`;

/** Flat-terrain joystick task on the pinned Go1 physics step. */
export class Go1JoystickFlatTerrain {
    readonly physics: Go1Batch;
    readonly actions: GPUBuffer;
    readonly results: GPUBuffer;
    readonly resultSchema = Result;
    readonly history: GPUBuffer;
    private readonly seed: GPUBuffer;
    private readonly firstObservation: GPUBuffer;
    private readonly waitThresholds: GPUBuffer;
    private readonly passes: Record<string, [GPUComputePipeline, GPUBindGroup]>;

    constructor(
        readonly device: GPUDevice,
        readonly numEnvs: number,
    ) {
        this.physics = new Go1Batch(device, numEnvs);
        const storage = (size: number) =>
            device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            });
        this.actions = storage(numEnvs * 48);
        this.results = storage(numEnvs * R.stride * 4);
        this.history = storage(numEnvs * H.stride * 4);
        this.firstObservation = storage(numEnvs * (R.observations + R.valueObservations) * 4);
        this.seed = device.createBuffer({
            size: 4,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.waitThresholds = device.createBuffer({
            size: waitThresholds.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(this.waitThresholds, 0, waitThresholds);
        const module = device.createShaderModule({ label: "Go1 joystick", code: shader });
        const buffers = [
            this.physics.bodies,
            this.actions,
            this.results,
            this.physics.resetMask,
            this.physics.resetStates,
            this.physics.targets,
            this.history,
            this.seed,
            this.firstObservation,
            this.waitThresholds,
        ];
        this.passes = Object.fromEntries(
            Object.entries({
                initialize: [2, 3, 4, 6, 7, 9],
                control: [0, 1, 2, 3, 5, 6],
                transition: [0, 1, 2, 3, 6, 8, 9],
                cacheFirstObservation: [0, 2, 3, 6, 8],
            }).map(([entryPoint, indices]) => {
                const pipeline = device.createComputePipeline({
                    layout: "auto",
                    compute: { module, entryPoint },
                });
                return [
                    entryPoint,
                    [
                        pipeline,
                        device.createBindGroup({
                            layout: pipeline.getBindGroupLayout(0),
                            entries: indices.map((binding) => ({
                                binding,
                                resource: { buffer: buffers[binding] },
                            })),
                        }),
                    ],
                ];
            }),
        );
        this.reset();
    }

    private dispatch(encoder: GPUCommandEncoder, name: string) {
        const [pipeline, group] = this.passes[name];
        const pass = encoder.beginComputePass({ label: name });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(this.numEnvs / 64));
        pass.end();
    }

    reset(seed = 0) {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        this.device.queue.writeBuffer(this.seed, 0, new Uint32Array([seed]));
        const e = this.device.createCommandEncoder();
        this.dispatch(e, "initialize");
        this.physics.encodeReset(e);
        this.dispatch(e, "cacheFirstObservation");
        this.device.queue.submit([e.finish()]);
        return this.results;
    }

    encodeBeforeReset(e: GPUCommandEncoder, capture: (encoder: GPUCommandEncoder) => void) {
        this.encode(e, capture);
    }

    encode(e: GPUCommandEncoder, beforeReset?: (encoder: GPUCommandEncoder) => void) {
        this.dispatch(e, "control");
        this.physics.encode(e);
        this.dispatch(e, "transition");
        beforeReset?.(e);
        this.physics.encodeReset(e);
    }

    dispose() {
        this.physics.dispose();
        for (const b of [
            this.actions,
            this.results,
            this.history,
            this.seed,
            this.firstObservation,
            this.waitThresholds,
        ])
            b.destroy();
    }
}

export const GO1: Task = {
    observations: R.observations,
    valueObservation: {
        size: R.valueObservations,
        offset: R.valueObservation,
        final: R.finalValueObservation,
    },
    actions: 12,
    episodeLength: task.episodeSteps,
    create: (device, worlds) => new Go1JoystickFlatTerrain(device, worlds),
};
