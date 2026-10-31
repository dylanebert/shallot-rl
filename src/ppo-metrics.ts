import tgpu from "typegpu";
import * as d from "typegpu/data";
import { rawCompute } from "./ppo-kernels";

export const LOSS_METRICS = [
    "total_loss",
    "policy_loss",
    "v_loss",
    "entropy_loss",
    "kl_mean",
    "policy_dist_mean_std",
    "policy_dist_max_std",
    "policy_dist_min_std",
    "policy_dist_mean_loc",
    "policy_dist_max_loc",
    "policy_dist_min_loc",
] as const;

export function trainingLosses(values: Float32Array) {
    return Object.fromEntries(LOSS_METRICS.map((name, i) => [`training/${name}`, values[i]]));
}

/** Brax losses.py 275-303; reduce samples first, then average minibatches.
 * Old logits follow the terminal observations in the rollout buffer.
 */
export function lossMetrics(
    n: number,
    actions: number,
    steps: number,
    trajectories: number,
    minibatches: number,
    activation: number,
    old: number,
    terms: number,
    metrics: number,
    bound: unknown,
) {
    const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128 * 7));
    return rawCompute(`{
        let lane=localId;
        var kl=0.0; var scaleSum=0.0; var scaleMax=-1e30; var scaleMin=1e30;
        var locSum=0.0; var locMax=-1e30; var locMin=1e30;
        for(var i=lane;i<${n}u;i+=128u){
            let sequence=i/${steps}u;let time=i%${steps}u;
            let index=bound.permutation[bound.batch.y*${trajectories}u+bound.batch.z*${trajectories / minibatches}u+sequence];
            for(var j=0u;j<${actions}u;j++){
                let loc=bound.memory[${activation}u+i*${2 * actions}u+j];
                let raw=bound.memory[${activation}u+i*${2 * actions}u+${actions}u+j];
                let scale=max(raw,0.0)+log(1.0+exp(-abs(raw)))+0.001;
                let offset=${old}u+(index*${steps}u+time)*${2 * actions}u;
                let oldLoc=bound.rollout[offset+j];let oldRaw=bound.rollout[offset+${actions}u+j];
                let oldScale=max(oldRaw,0.0)+log(1.0+exp(-abs(oldRaw)))+0.001;
                kl+=log(scale/oldScale+1e-5)+(oldScale*oldScale+(oldLoc-loc)*(oldLoc-loc))/(2.0*scale*scale)-0.5;
                scaleSum+=scale;scaleMax=max(scaleMax,scale);scaleMin=min(scaleMin,scale);
                locSum+=loc;locMax=max(locMax,loc);locMin=min(locMin,loc);
            }
        }
        tree[lane]=kl;tree[128u+lane]=scaleSum;tree[256u+lane]=scaleMax;tree[384u+lane]=scaleMin;
        tree[512u+lane]=locSum;tree[640u+lane]=locMax;tree[768u+lane]=locMin;workgroupBarrier();
        for(var stride=64u;stride>0u;stride/=2u){if(lane<stride){
            tree[lane]+=tree[lane+stride];tree[128u+lane]+=tree[128u+lane+stride];
            tree[256u+lane]=max(tree[256u+lane],tree[256u+lane+stride]);
            tree[384u+lane]=min(tree[384u+lane],tree[384u+lane+stride]);
            tree[512u+lane]+=tree[512u+lane+stride];
            tree[640u+lane]=max(tree[640u+lane],tree[640u+lane+stride]);
            tree[768u+lane]=min(tree[768u+lane],tree[768u+lane+stride]);
        }workgroupBarrier();}
        if(lane<11u){var value=0.0;
            if(lane<4u){value=bound.memory[${terms}u+lane];}
            else {value=tree[(lane-4u)*128u];
                if(lane==4u){value/=${n}.0;}
                if(lane==5u || lane==8u){value/=${n * actions}.0;}
            }
            let batch=bound.batch.x;
            var previous=0.0;if(batch!=0u){previous=bound.memory[${metrics}u+lane];}
            bound.memory[${metrics}u+lane]=previous+(value-previous)/f32(batch+1u);
        }
    }`).$uses({ tree, bound });
}
