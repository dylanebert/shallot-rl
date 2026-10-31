import tgpu from "typegpu";
import * as d from "typegpu/data";
import { swish4, swishDerivative4 } from "./math";
import { rawCompute } from "./ppo-kernels";

export function packedRead(offset: number, index: string) {
    const base = `${Math.floor(offset / 4)}u+(${index})/4u`;
    const x = `bound.memory[${base}]`,
        y = `bound.memory[${base}+1u]`;
    return offset % 4 === 0
        ? x
        : offset % 4 === 1
          ? `vec4f(${x}.yzw,${y}.x)`
          : offset % 4 === 2
            ? `vec4f(${x}.zw,${y}.xy)`
            : `vec4f(${x}.w,${y}.xyz)`;
}

/** Packed f32 GEMM, 32x32 tiles, four vec4 accumulators per invocation.
 * Logical transposes change cooperative loads, not storage on the host.
 */
export function packedMatmul(options: {
    m: number;
    n: number;
    k: number;
    split?: number;
    bound: unknown;
    leftOffset: number;
    leftStride: number;
    rightOffset: number;
    rightStride: number;
    transposeLeft?: boolean;
    transposeRight?: boolean;
    store: string;
    biasStore?: string;
}) {
    const {
        m,
        n,
        k,
        bound,
        leftOffset,
        leftStride,
        rightOffset,
        rightStride,
        transposeLeft,
        transposeRight,
        store,
    } = options;
    const split = options.split ?? k,
        columns = Math.ceil(n / 32),
        tiles = Math.ceil(m / 32) * columns;
    const a = tgpu.workgroupVar(d.arrayOf(d.vec4f, 256)),
        b = tgpu.workgroupVar(d.arrayOf(d.vec4f, 256));
    const aRow = transposeLeft ? "rowBase+(index%8u)*4u" : "rowBase+index/8u";
    const aK = transposeLeft ? "base+index/8u" : "base+(index%8u)*4u";
    // XOR the packed K index with the output-column block so neighboring
    // lanes do not read the same strided shared-memory bank in hidden deltas.
    const bCol = transposeRight ? "colBase+index/8u" : "colBase+(index%8u)*4u";
    const bK = transposeRight ? "base+(index%8u)*4u" : "base+index/8u";
    const aRead = packedRead(
        leftOffset,
        transposeLeft ? `ka*${leftStride}u+row` : `row*${leftStride}u+ka`,
    );
    const bRead = packedRead(
        rightOffset,
        transposeRight ? `col*${rightStride}u+kb` : `kb*${rightStride}u+col`,
    );
    const kernel = rawCompute(
        `{
        let local=localId;let group=groupId.x;let part=group/${tiles}u;let tile=group%${tiles}u;
        let rowBase=(tile/${columns}u)*32u;let colBase=(tile%${columns}u)*32u;
        let lr=local/8u;let lc=local%8u;
        let end=min((part+1u)*${split}u,${k}u);
        ${options.biasStore ? "var bias=vec4f(0.0);" : ""}
        var acc0=vec4f(0.0);var acc1=vec4f(0.0);var acc2=vec4f(0.0);var acc3=vec4f(0.0);
        for(var base=part*${split}u;base<end;base+=32u){
            for(var index=local;index<256u;index+=64u){
                let row=${aRow};let ka=${aK};var av=vec4f(0.0);
                ${m % 32 === 0 && k % 32 === 0 && split % 32 === 0 ? `av=${aRead};` : `if(row<${m}u && ka<end){av=${aRead};}`}
                a[index]=av;
                let col=${bCol};let kb=${bK};var bv=vec4f(0.0);
                ${n % 32 === 0 && k % 32 === 0 && split % 32 === 0 ? `bv=${bRead};` : `if(col<${n}u && kb<end){bv=${bRead};}`}
                b[${transposeRight ? "(index/8u)*8u+((index%8u)^(index/32u))" : "index"}]=bv;
            }
            workgroupBarrier();
            ${
                transposeRight
                    ? `
                for(var kk=0u;kk<8u;kk++){
                    let bk=kk^lc;
                    let b0=b[(lc*4u)*8u+bk];let b1=b[(lc*4u+1u)*8u+bk];let b2=b[(lc*4u+2u)*8u+bk];let b3=b[(lc*4u+3u)*8u+bk];
                    let bx=vec4f(b0.x,b1.x,b2.x,b3.x);let by=vec4f(b0.y,b1.y,b2.y,b3.y);
                    let bz=vec4f(b0.z,b1.z,b2.z,b3.z);let bw=vec4f(b0.w,b1.w,b2.w,b3.w);
                    ${Array.from({ length: 4 }, (_, r) => `let av${r}=a[(lr*4u+${r}u)*8u+kk];acc${r}=fma(vec4f(av${r}.x),bx,acc${r});acc${r}=fma(vec4f(av${r}.y),by,acc${r});acc${r}=fma(vec4f(av${r}.z),bz,acc${r});acc${r}=fma(vec4f(av${r}.w),bw,acc${r});`).join("\n")}
                }
            `
                    : transposeLeft
                      ? `
                for(var kk=0u;kk<32u;kk++){
                    let av=a[kk*8u+lr];let bv=b[kk*8u+lc];
                    ${options.biasStore ? "if(rowBase==0u && lr==0u){bias+=bv;}" : ""}
                    acc0=fma(vec4f(av.x),bv,acc0);acc1=fma(vec4f(av.y),bv,acc1);acc2=fma(vec4f(av.z),bv,acc2);acc3=fma(vec4f(av.w),bv,acc3);
                }
            `
                      : `
                for(var kk=0u;kk<8u;kk++){
                    let b0=b[(kk*4u)*8u+lc];let b1=b[(kk*4u+1u)*8u+lc];let b2=b[(kk*4u+2u)*8u+lc];let b3=b[(kk*4u+3u)*8u+lc];
                    ${Array.from({ length: 4 }, (_, r) => `let av${r}=a[(lr*4u+${r}u)*8u+kk];acc${r}=fma(vec4f(av${r}.x),b0,acc${r});acc${r}=fma(vec4f(av${r}.y),b1,acc${r});acc${r}=fma(vec4f(av${r}.z),b2,acc${r});acc${r}=fma(vec4f(av${r}.w),b3,acc${r});`).join("\n")}
                }
            `
            }
            workgroupBarrier();
        }
        ${options.biasStore ? `if(rowBase==0u && lr==0u){let col=colBase+lc*4u;if(col<${n}u){let value=bias;${options.biasStore}}}` : ""}
        ${Array.from({ length: 4 }, (_, r) => `{let row=rowBase+lr*4u+${r}u;let col=colBase+lc*4u;if(row<${m}u && col<${n}u){let value=acc${r};${store}}}`).join("\n")}
    }`,
        64,
    ).$uses({ a, b, bound, swish4, swishDerivative4 });
    return { kernel, count: tiles * Math.ceil(k / split) * 128 };
}
