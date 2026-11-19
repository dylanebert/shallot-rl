import tgpu from "typegpu";
import * as d from "typegpu/data";
import { rawCompute } from "./ppo-kernels";

export type GradientPart = { weight: number; size: number; partial: number };
export type AdamLayout = {
    parameters: number;
    gradient: number;
    firstMoment: number;
    secondMoment: number;
};

function adamStore(layout: AdamLayout, stepOffset: number, learningRate = 0.001) {
    const { gradient, firstMoment: m, secondMoment: v } = layout;
    return `
        bound.memory[${gradient}u+output]=g;
        let m=0.9*bound.memory[${m}u+output]+0.1*g;
        let v=0.999*bound.memory[${v}u+output]+0.001*g*g;
        let step=f32(min(bound.counters[2]+${stepOffset}u,2147483647u));
        let correctedM=m/(1.0-pow(0.9,step));let correctedV=v/(1.0-pow(0.999,step));
        bound.memory[output]-=${learningRate}f*correctedM/(sqrt(correctedV)+1e-8);
        bound.memory[${m}u+output]=m;bound.memory[${v}u+output]=v;`;
}

/** XLA reduction/consumer fusion: no parameter changes until all backward work ends. */
export function finishAdam(
    layout: AdamLayout,
    parts: readonly GradientPart[],
    splits: number,
    bound: unknown,
    stepOffset = 1,
    learningRate = 0.001,
) {
    const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
    const kernel = rawCompute(`{
        let local=id.x%128u;let lane=local%8u;let output=(id.x/128u)*16u+local/8u;
        var sum=0.0;
        if(output<${layout.parameters}u){
            var offset=0u;var stride=0u;
            ${parts.map((part, i) => `${i ? "else " : ""}if(output>=${part.weight}u && output<${part.weight + part.size}u){offset=${part.partial}u+output-${part.weight}u;stride=${part.size}u;}`).join("\n")}
            for(var split=lane;split<${splits}u;split+=8u){sum+=bound.memory[offset+split*stride];}
        }
        tree[local]=sum;workgroupBarrier();
        for(var stride=4u;stride>0u;stride/=2u){if(lane<stride){tree[local]+=tree[local+stride];}workgroupBarrier();}
        if(lane==0u && output<${layout.parameters}u){let g=tree[local];${adamStore(layout, stepOffset, learningRate)}}
    }`).$uses({ tree, bound });
    return { kernel, count: Math.ceil(layout.parameters / 16) * 128 };
}

export function adamOnly(
    layout: AdamLayout,
    bound: unknown,
    stepOffset = 1,
    learningRate = 0.001,
    scale?: number,
) {
    const g = `bound.memory[${layout.gradient}u+output]`;
    return rawCompute(
        `{let output=id.x;if(output<${layout.parameters}u){let g=${g}${scale === undefined ? "" : `*bound.memory[${scale}u]`};${adamStore(layout, stepOffset, learningRate)}}}`,
    ).$uses({ bound });
}

export function gradientNorm(layout: AdamLayout, scratch: number, max: number, bound: unknown) {
    const chunk = 4096;
    const groups = Math.ceil(layout.parameters / chunk);
    const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
    const reduce = `tree[localId]=sum;workgroupBarrier();
        for(var stride=64u;stride>0u;stride/=2u){if(localId<stride){tree[localId]+=tree[localId+stride];}workgroupBarrier();}`;
    const partials = rawCompute(`{
        var sum=0.0;
        let start=groupId.x*${chunk}u;
        for(var i=start+localId;i<min(start+${chunk}u,${layout.parameters}u);i+=128u){let g=bound.memory[${layout.gradient}u+i];sum+=g*g;}
        ${reduce}
        if(localId==0u){bound.memory[${scratch}u+groupId.x]=tree[0];}
    }`).$uses({ tree, bound });
    const finish = rawCompute(`{
        var sum=0.0;
        for(var i=localId;i<${groups}u;i+=128u){sum+=bound.memory[${scratch}u+i];}
        ${reduce}
        if(localId==0u){let norm=sqrt(tree[0]);bound.memory[${scratch}u]=${max}f/max(norm,${max}f);}
    }`).$uses({ tree, bound });
    return { partials, finish, count: groups * 128 };
}

export function gradientFinish(
    part: GradientPart,
    gradient: number,
    splits: number,
    bound: unknown,
) {
    const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
    return rawCompute(`{
        let local=id.x%128u;let lane=local%8u;let output=(id.x/128u)*16u+local/8u;var sum=0.0;
        if(output<${part.size}u){for(var split=lane;split<${splits}u;split+=8u){sum+=bound.memory[${part.partial}u+split*${part.size}u+output];}}
        tree[local]=sum;workgroupBarrier();for(var stride=4u;stride>0u;stride/=2u){if(lane<stride){tree[local]+=tree[local+stride];}workgroupBarrier();}
        if(lane==0u&&output<${part.size}u){bound.memory[${gradient + part.weight}u+output]=tree[local];}
    }`).$uses({ tree, bound });
}
