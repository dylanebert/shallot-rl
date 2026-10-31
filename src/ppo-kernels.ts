import tgpu from "typegpu";
import * as d from "typegpu/data";
import { swish, swishDerivative } from "./math";

export const rawCompute = (source: string, workgroupSize = 128) =>
    tgpu.computeFn({
        workgroupSize: [workgroupSize],
        in: {
            id: d.builtin.globalInvocationId,
            groupId: d.builtin.workgroupId,
            localId: d.builtin.localInvocationIndex,
        },
    })(source);

/** Shared-memory GEMM with static register blocks, guarded only at ragged edges. */
export function matmul(options: {
    m: number;
    n: number;
    k: number;
    bound: unknown;
    left: (row: string, k: string) => string;
    right: (k: string, column: string) => string;
    store: string;
    transposeLeft?: boolean;
    transposeRight?: boolean;
    split?: number;
    biasStore?: string;
}) {
    const { m, n, k, left, right, store, transposeLeft, transposeRight } = options;
    const tm = m <= 32 ? Math.ceil(m / 8) * 8 : 64,
        tn = n > 32 ? 64 : n > 16 ? 32 : 16,
        tk = 16;
    const split = options.split ?? k,
        columns = Math.ceil(n / tn),
        tiles = Math.ceil(m / tm) * columns;
    const a = tgpu.workgroupVar(d.arrayOf(d.f32, tm * tk)),
        b = tgpu.workgroupVar(d.arrayOf(d.f32, tk * tn));
    const ar = transposeLeft ? `index%${tm}u` : `index/${tk}u`,
        ak = transposeLeft ? `index/${tm}u` : `index%${tk}u`;
    const bk = transposeRight ? `index%${tk}u` : `index/${tn}u`,
        bc = transposeRight ? `index/${tk}u` : `index%${tn}u`;
    const fullK = k % tk === 0 && split % tk === 0;
    const aLoad =
        m % tm === 0 && fullK
            ? `let av=${left("row", "ka")};`
            : `var av=0.0;if(row<${m}u&&ka<end){av=${left("row", "ka")};}`;
    const bLoad =
        n % tn === 0 && fullK
            ? `let bv=${right("kb", "col")};`
            : `var bv=0.0;if(kb<end&&col<${n}u){bv=${right("kb", "col")};}`;
    const output = m % tm === 0 && n % tn === 0 ? store : `if(row<${m}u&&col<${n}u){${store}}`;
    const kernel = rawCompute(`{
        let local=localId;let group=groupId.x;let part=group/${tiles}u;let tile=group%${tiles}u;
        let rowBase=(tile/${columns}u)*${tm}u;let colBase=(tile%${columns}u)*${tn}u;
        let end=min((part+1u)*${split}u,${k}u);
        ${Array.from({ length: ((tm / 8) * tn) / 16 }, (_, i) => `var acc${i}=0.0;`).join("\n")}
        ${options.biasStore ? Array.from({ length: tn / 16 }, (_, c) => `var bias${c}=0.0;`).join("\n") : ""}
        for(var base=part*${split}u;base<end;base+=${tk}u){
            for(var index=local;index<${tm * tk}u;index+=128u){let row=rowBase+${ar};let ka=base+${ak};${aLoad}a[(${ar})*${tk}u+(${ak})]=av;}
            for(var index=local;index<${tk * tn}u;index+=128u){let kb=base+${bk};let col=colBase+${bc};${bLoad}b[(${bk})*${tn}u+(${bc})]=bv;}
            workgroupBarrier();
            ${Array.from(
                { length: tk },
                (_, kk) => `{
                ${Array.from({ length: tn / 16 }, (_, c) => `let b${c}=b[${kk * tn + c * 16}u+local%16u];${options.biasStore ? `if(rowBase==0u && local<16u){bias${c}+=b${c};}` : ""}`).join("\n")}
                ${Array.from({ length: tm / 8 }, (_, r) => `let a${r}=a[(local/16u+${r * 8}u)*${tk}u+${kk}u];\n${Array.from({ length: tn / 16 }, (_, c) => `acc${(r * tn) / 16 + c}=fma(a${r},b${c},acc${(r * tn) / 16 + c});`).join("\n")}`).join("\n")}
            }`,
            ).join("\n")}
            workgroupBarrier();
        }
        ${options.biasStore ? Array.from({ length: tn / 16 }, (_, c) => `if(rowBase==0u && local<16u){let col=colBase+local+${c * 16}u;if(col<${n}u){let value=bias${c};${options.biasStore}}}`).join("\n") : ""}
        ${Array.from({ length: tm / 8 }, (_, r) => Array.from({ length: tn / 16 }, (_, c) => `{let row=rowBase+local/16u+${r * 8}u;let col=colBase+local%16u+${c * 16}u;let value=acc${(r * tn) / 16 + c};${output}}`).join("\n")).join("\n")}
    }`).$uses({ a, b, bound: options.bound, swish, swishDerivative });
    return { kernel, count: tiles * Math.ceil(k / split) * 128 };
}

export function reduction(
    channels: number,
    chunks: number,
    length: number,
    load: string,
    store: string,
    bound: unknown,
) {
    const tree = tgpu.workgroupVar(d.arrayOf(d.f32, 128));
    return rawCompute(`{let local=localId;let group=groupId.x;let channel=group%${channels}u;let chunk=group/${channels}u;var sum=0.0;
        for(var index=chunk*${length}u+local;index<min((chunk+1u)*${length}u,${chunks * length}u);index+=128u){${load}}
        tree[local]=sum;workgroupBarrier();for(var stride=64u;stride>0u;stride/=2u){if(local<stride){tree[local]+=tree[local+stride];}workgroupBarrier();}
        if(local==0u){let value=tree[0];${store}}
    }`).$uses({ tree, bound });
}
