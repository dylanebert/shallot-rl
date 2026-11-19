import tgpu from "typegpu";
import * as d from "typegpu/data";
import { rawCompute } from "./ppo-kernels";

export type AdvantageShape = {
    trajectories: number;
    steps: number;
    observations: number;
    actions: number;
    minibatches: number;
    discounting?: number;
    rewardScaling?: number;
};
export type AdvantageLayout = {
    n: number;
    b: number;
    row: number;
    returns: number;
    advantage: number;
    value: number;
    scratch: number;
};

/** Producer/reduction fusion: sum each trajectory's already-resident advantages. */
export function gaeMean(shape: AdvantageShape, l: AdvantageLayout, bound: unknown, fused = true) {
    const { trajectories, steps: t, observations: o, actions: a } = shape;
    const discounting = shape.discounting ?? 0.995;
    const rewardScaling = shape.rewardScaling ?? 10;
    const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
    const kernel = rawCompute(`{
        let sequence=id.x;var sum=0.0;
        if(sequence<${l.b}u){
            let index=bound.permutation[bound.batch.y*${trajectories}u+bound.batch.z*${l.b}u+sequence];
            var carry=0.0;var nextValue=bound.memory[${l.value + l.n}u+sequence];var nextReturn=nextValue;
            for(var reverse=0u;reverse<${t}u;reverse++){
                let time=${t - 1}u-reverse;let sample=sequence*${t}u+time;
                let offset=(index*${t}u+time)*${l.row}u+${o + a}u;
                let reward=${rewardScaling}f*bound.rollout[offset+1u];let mask=1.0-bound.rollout[offset+3u];
                let continuation=1.0-(1.0-bound.rollout[offset+2u])*mask;
                let value=bound.memory[${l.value}u+sample];
                let delta=(reward+${discounting}f*continuation*nextValue-value)*mask;
                carry=delta+${discounting}f*continuation*mask*0.95*carry;
                let result=carry+value;let advantage=(reward+${discounting}f*continuation*nextReturn-value)*mask;
                bound.memory[${l.returns}u+sample]=result;bound.memory[${l.advantage}u+sample]=advantage;
                ${fused ? "sum+=advantage;" : ""}
                nextValue=value;nextReturn=result;
            }
        }
        ${
            fused
                ? `let local=localId;tree[local]=sum;workgroupBarrier();
        for(var stride=64u;stride>0u;stride/=2u){if(local<stride){tree[local]+=tree[local+stride];}workgroupBarrier();}
        if(local==0u){bound.memory[${l.scratch}u+groupId.x]=tree[0];}`
                : ""
        }
    }`).$uses({ tree, bound });
    return { kernel, count: l.b };
}
