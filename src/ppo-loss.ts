import tgpu from "typegpu";
import * as d from "typegpu/data";
import { rawCompute } from "./ppo-kernels";

/** XLA reduction epilogue: three loss sums, their total, and the step store. */
export function lossFinish(
    chunks: number,
    partial: number,
    terms: number,
    bound: unknown,
    advance = true,
) {
    const tree = tgpu.workgroupVar(d.arrayOf(d.vec3f, 128));
    return rawCompute(`{
        let local=localId;var sum=vec3f(0.0);
        for(var index=local;index<${chunks}u;index+=128u){let base=${partial}u+index*3u;sum+=vec3f(bound.memory[base],bound.memory[base+1u],bound.memory[base+2u]);}
        tree[local]=sum;workgroupBarrier();
        for(var stride=64u;stride>0u;stride/=2u){if(local<stride){tree[local]+=tree[local+stride];}workgroupBarrier();}
        if(local==0u){let value=tree[0];bound.memory[${terms + 1}u]=value.x;bound.memory[${terms + 2}u]=value.y;bound.memory[${terms + 3}u]=value.z;bound.memory[${terms}u]=value.x+value.y+value.z;
        ${advance ? "bound.counters[2]=min(bound.counters[2]+1u,2147483647u);" : ""}}
    }`).$uses({ tree, bound });
}
