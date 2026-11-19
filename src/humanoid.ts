import { BODY_LAYOUT, HumanoidBatch, humanoidModel } from "@dylanebert/shallot-gpu-physics";
import * as d from "typegpu/data";
import { humanoidRates } from "./humanoid-rates";
import { HUMANOID_RESULT as R, HUMANOID_TASK as T } from "./humanoid-task";
import type { Task } from "./task";

const Result = d.struct({
    observation: d.arrayOf(d.f32, T.observations),
    finalObservation: d.arrayOf(d.f32, T.observations),
    reward: d.f32,
    terminated: d.u32,
    truncated: d.u32,
    steps: d.u32,
    state: d.u32,
});
type V = readonly number[];
const cross = (a: V, b: V) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const dot = (a: V, b: V) => a.reduce((s, x, i) => s + x * b[i], 0);
const inv = (q: V) => [-q[0], -q[1], -q[2], q[3]];
const mul = (a: V, b: V) => [
    ...cross(a, b).map((x, i) => x + a[3] * b[i] + b[3] * a[i]),
    a[3] * b[3] - dot(a.slice(0, 3), b.slice(0, 3)),
];
const rotate = (q: V, v: V) => {
    const t = cross(q, v).map((x) => 2 * x);
    const c = cross(q, t);
    return v.map((x, i) => x + q[3] * t[i] + c[i]);
};
const literal = (v: V) => `vec${v.length}f(${v.map((x) => `${x.toExponential(12)}`).join(",")})`;
const wideLiteral = (v: V) =>
    `Wide3(${v.map((x) => `Wide(${Math.fround(x).toExponential(12)},${(x - Math.fround(x)).toExponential(12)})`).join(",")})`;
const model = humanoidModel();
const norm = (v: V) => v.map((x) => x / Math.hypot(...v));
function shader() {
    const { stride, position: p, rotation: q, linearVelocity: v, angularVelocity: w } = BODY_LAYOUT;
    const n = model.bodies.length;
    const { layout: L, reward, termination } = T;
    const jointOrder = T.jointGroups.flat();
    const jointCode = T.jointGroups
        .map((group) => {
            const first = model.motors[group[0]],
                last = model.motors[group[group.length - 1]];
            const rest = mul(inv(model.bodies[first.a].rotation), model.bodies[first.b].rotation);
            const a = rotate(inv(rest), first.axis),
                c = last.axis;
            const b =
                group.length === 3
                    ? norm(cross(a, c)).map((x) => x * model.motors[group[1]].sign)
                    : norm(cross(c, a));
            const handed = dot(cross(a, b), c);
            const names = group.map((i) => jointOrder.indexOf(i));
            const angle =
                group.length === 1
                    ? `let t=dot(rel.xyz,${literal(c)}); o[${names[0]}]=atan2(2.0*rel.w*t,rel.w*rel.w-t*t);`
                    : `let a=${literal(a)}; let b=${literal(b)}; let c=${literal(c)}; let h=${handed.toFixed(1)};
               let rc=rot(rel,c); let ra=rot(rel,a); let rb=rot(rel,b);
               o[${names[0]}]=atan2(-h*dot(b,rc),dot(c,rc));
               o[${names.at(-1)}]=atan2(-h*dot(a,rb),dot(a,ra));
               ${group.length === 3 ? `o[${names[1]}]=asin(clamp(h*dot(a,rc),-1.0,1.0));` : ""}`;
            // Motor-dual rates use the parent-carried first, child-carried last
            // and signed normal middle axes, not Box3D joint velocities.
            // Preserve residuals until the final rate: large velocities leave
            // only a few f32 ulps inside the absolute observation bound.
            // Off the hinge manifold these rates need not differentiate the chart.
            return `{let qa=quat(world,${first.a}u); let qb=quat(world,${first.b}u);
            let rel=qm(${literal(inv(rest))},qm(qi(qa),qb)); ${angle}
            let omega=wide3Sub(wide3(angular(world,${first.b}u)),wide3(angular(world,${first.a}u)));
            let lastAxis=wideRotate(qb,${wideLiteral(last.axis)});
            ${
                group.length === 1
                    ? `let rate=wideDot(omega,lastAxis);o[${L.jointRates + names[0]}]=rate.hi+rate.lo;`
                    : `let firstAxis=wideRotate(qa,${wideLiteral(first.axis)});
            let rates=wideRates(firstAxis,lastAxis,omega,${group.length === 3 ? model.motors[group[1]].sign.toFixed(1) : "1.0"});
            o[${L.jointRates + names[0]}]=rates.x;o[${L.jointRates + names.at(-1)!}]=rates.z;
            ${group.length === 3 ? `o[${L.jointRates + names[1]}]=rates.y;` : ""}`
            }
        }`;
        })
        .join("\n");
    const com = model.bodies
        .slice(1)
        .map((b, i) => `com+=${b.mass.toExponential(12)}*linear(world,${i + 1}u);`)
        .join("\n");
    return `
@group(0) @binding(0) var<storage,read> bodies:array<f32>;
@group(0) @binding(1) var<storage,read> actions:array<f32>;
@group(0) @binding(2) var<storage,read_write> results:array<u32>;
@group(0) @binding(3) var<storage,read_write> mask:array<u32>;
${humanoidRates}
fn qm(a:vec4f,b:vec4f)->vec4f{return vec4f(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));}
fn qi(q:vec4f)->vec4f{return vec4f(-q.xyz,q.w);}
fn rot(q:vec4f,v:vec3f)->vec3f{let x=q.x;let y=q.y;let z=q.z;let w=q.w;return vec3f(
 fma(1.0-2.0*fma(y,y,z*z),v.x,fma(2.0*fma(x,y,-z*w),v.y,2.0*fma(x,z,y*w)*v.z)),
 fma(2.0*fma(x,y,z*w),v.x,fma(1.0-2.0*fma(x,x,z*z),v.y,2.0*fma(y,z,-x*w)*v.z)),
 fma(2.0*fma(x,z,-y*w),v.x,fma(2.0*fma(y,z,x*w),v.y,(1.0-2.0*fma(x,x,y*y))*v.z)));}
fn row(world:u32,b:u32)->u32{return (world*${n}u+b)*${stride}u;}
fn vector(world:u32,b:u32,l:u32)->vec3f{let r=row(world,b)+l;return vec3f(bodies[r],bodies[r+1u],bodies[r+2u]);}
fn quat(world:u32,b:u32)->vec4f{let r=row(world,b)+${q}u;return vec4f(bodies[r],bodies[r+1u],bodies[r+2u],bodies[r+3u]);}
fn angular(world:u32,b:u32)->vec3f{return vector(world,b,${w}u);}
fn linear(world:u32,b:u32)->vec3f{return vector(world,b,${v}u);}
fn origin(world:u32,b:u32)->vec3f{let centers=array<vec3f,${n}>(${model.bodies.map((b) => literal(b.center)).join(",")});return vector(world,b,${p}u)-rot(quat(world,b),centers[b]);}
fn zup(v:vec3f)->vec3f{return vec3f(v.x,-v.z,v.y);}
fn observation(world:u32)->array<f32,${T.observations}>{
 rateZero=results[world*${R.stride}u+${R.state}u]; // reserved state word, initialized to zero
 var o:array<f32,${T.observations}>;
 ${jointCode}
 let torso=quat(world,${T.torso}u); let pos=origin(world,${T.torso}u);
 o[${L.headHeight}]=(pos+rot(torso,vec3f(${T.head.join(",")}))).y;
 // Jointless hands/head are welded into their parent's body in the translation.
 let extremities=array<vec3f,${T.extremities.length}>(${T.extremities.map((point) => `origin(world,${point.body}u)${"offset" in point ? `+rot(quat(world,${point.body}u),vec3f(${point.offset.join(",")}))` : ""}`).join(",")});
 for(var k=0u;k<${T.extremities.length}u;k++){let e=rot(qi(torso),extremities[k]-pos);for(var j=0u;j<3u;j++){o[${L.extremities}u+3u*k+j]=e[j];}}
 let vertical=rot(qi(torso),vec3f(0,1,0));
 var com=vec3f(0); ${com} com=zup(com/${model.bodies.reduce((s, b) => s + b.mass, 0).toExponential(12)});
 // Root qvel: body-origin translation in global z-up, angular velocity in torso frame.
 let root= zup(linear(world,${T.torso}u)-cross(angular(world,${T.torso}u),rot(torso,${literal(model.bodies[T.torso].center)})));
 let spin=rot(qi(torso),angular(world,${T.torso}u));
 for(var j=0u;j<3u;j++){o[${L.vertical}u+j]=vertical[j];o[${L.comVelocity}u+j]=com[j];o[${L.rootVelocity}u+j]=root[j];o[${L.torsoSpin}u+j]=spin[j];}
 return o;
}
fn observe(world:u32){let o=observation(world);for(var j=0u;j<${T.observations}u;j++){results[world*${R.stride}u+j]=bitcast<u32>(o[j]);}}
@compute @workgroup_size(64) fn initialize(@builtin(global_invocation_id) id:vec3u){let world=id.x;if(world>=arrayLength(&mask)){return;} mask[world]=1u;for(var j=0u;j<${R.stride}u;j++){results[world*${R.stride}u+j]=0u;}}
@compute @workgroup_size(64) fn afterReset(@builtin(global_invocation_id) id:vec3u){let world=id.x;if(world>=arrayLength(&mask)){return;}if(mask[world]!=0u){observe(world);}}
@compute @workgroup_size(64) fn evaluate(@builtin(global_invocation_id) id:vec3u){
 let world=id.x;if(world>=arrayLength(&mask)){return;}let base=world*${R.stride}u;let o=observation(world);
 var invalid=false;
 for(var b=1u;b<${n}u;b++){for(var j=0u;j<4u;j++){
 let bits=bitcast<u32>(bodies[row(world,b)+${termination.quaternion}u+j]);invalid=invalid||((bits&0x7fffffffu)>0x7f800000u);
 if(j<3u){let lanes=array<u32,3>(${termination.vectors.map((offset) => `${offset}u`).join(",")});for(var k=0u;k<3u;k++){let bits=bitcast<u32>(bodies[row(world,b)+lanes[k]+j]);invalid=invalid||((bits&0x7fffffffu)>0x7f800000u);}}
 }}
 for(var j=0u;j<${T.observations}u;j++){results[base+j]=bitcast<u32>(o[j]);results[base+${R.finalObservation}u+j]=bitcast<u32>(o[j]);}
 let height=max(0.0,(${reward.standHeight}-o[${L.headHeight}])/${reward.heightMargin});let standing=exp(-${reward.standFalloff}*height*height);
 let upright=clamp((o[${L.vertical + 2}]+1.0)/${reward.uprightMargin},0.0,1.0);
 var control=0.0;for(var j=0u;j<${T.actions}u;j++){let a=actions[world*${T.actions}u+j];control+=max(0.0,1.0-a*a);}control=(${reward.controlBaseline.toFixed(1)}+control/${T.actions.toFixed(1)})/${(reward.controlBaseline + 1).toFixed(1)};
 let speed=length(vec2f(o[${L.comVelocity}],o[${L.comVelocity + 1}]));let moving=(${reward.moveWeight.toFixed(1)}*clamp(speed,0.0,${reward.targetSpeed.toFixed(1)})+1.0)/${(reward.moveWeight + 1).toFixed(1)};
 results[base+${R.reward}u]=bitcast<u32>(select(standing*upright*control*moving,${termination.reward.toFixed(1)},invalid));
 results[base+${R.terminated}u]=u32(invalid);results[base+${R.steps}u]++;let truncated=results[base+${R.steps}u]>=${T.episodeLength}u;results[base+${R.truncated}u]=u32(truncated);
 mask[world]=u32(invalid||truncated);if(mask[world]!=0u){results[base+${R.steps}u]=0u;}
}`;
}

/** HumanoidWalk on translated Box3D bodies; same-step default-pose autoreset. */
export class HumanoidWalk {
    readonly physics: HumanoidBatch;
    readonly actions: GPUBuffer;
    readonly results: GPUBuffer;
    readonly resultSchema = Result;
    private readonly pipelines: GPUComputePipeline[];
    private readonly group: GPUBindGroup;
    constructor(
        readonly device: GPUDevice,
        readonly numEnvs: number,
    ) {
        this.physics = new HumanoidBatch(device, numEnvs);
        const buffer = (size: number) =>
            device.createBuffer({
                size,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
        this.actions = buffer(numEnvs * T.actions * 4);
        this.results = buffer(numEnvs * d.sizeOf(Result));
        const module = device.createShaderModule({ code: shader() });
        const layout = device.createBindGroupLayout({
            entries: [0, 1, 2, 3].map((binding) => ({
                binding,
                visibility: GPUShaderStage.COMPUTE,
                buffer: { type: binding < 2 ? "read-only-storage" : "storage" },
            })),
        });
        this.pipelines = ["initialize", "evaluate", "afterReset"].map((entryPoint) =>
            device.createComputePipeline({
                layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
                compute: { module, entryPoint },
            }),
        );
        this.group = device.createBindGroup({
            layout,
            entries: [this.physics.bodies, this.actions, this.results, this.physics.resetMask].map(
                (buffer, binding) => ({ binding, resource: { buffer } }),
            ),
        });
        this.reset();
    }
    private dispatch(e: GPUCommandEncoder, k: number) {
        const pass = e.beginComputePass();
        pass.setPipeline(this.pipelines[k]);
        pass.setBindGroup(0, this.group);
        pass.dispatchWorkgroups(Math.ceil(this.numEnvs / 64));
        pass.end();
    }
    reset(seed: number = T.reset.defaultSeed): GPUBuffer {
        if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
            throw new Error("seed must be a u32");
        const e = this.device.createCommandEncoder();
        this.dispatch(e, 0);
        this.physics.encodeReset(e);
        this.dispatch(e, 2);
        this.device.queue.submit([e.finish()]);
        return this.results;
    }
    encode(e: GPUCommandEncoder, beforeReset?: (e: GPUCommandEncoder) => void) {
        e.copyBufferToBuffer(this.actions, 0, this.physics.actions, 0, this.actions.size);
        this.physics.encode(e);
        this.encodeTransition(e, beforeReset);
    }
    /** Evaluate current body rows, capture pre-reset state if requested, then
     * restore only finished worlds and refresh their next-policy observations. */
    encodeTransition(e: GPUCommandEncoder, beforeReset?: (e: GPUCommandEncoder) => void) {
        this.dispatch(e, 1);
        beforeReset?.(e);
        this.physics.encodeReset(e);
        this.dispatch(e, 2);
    }
    dispose() {
        this.actions.destroy();
        this.results.destroy();
        this.physics.dispose();
    }
}
export const HUMANOID: Task = {
    observations: T.observations,
    actions: T.actions,
    episodeLength: T.episodeLength,
    create: (device, worlds) => new HumanoidWalk(device, worlds),
};
