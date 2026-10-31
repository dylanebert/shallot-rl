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
        var acc0=vec4f(0.0);var acc1=vec4f(0.0);var acc2=vec4f(0.0);var acc3=vec4f(0.0);
        for(var base=part*${split}u;base<end;base+=32u){
            for(var index=local;index<256u;index+=64u){
                let row=${aRow};let ka=${aK};var av=vec4f(0.0);
                ${m % 32 === 0 && k % 32 === 0 && split % 32 === 0 ? `av=${aRead};` : `if(row<${m}u && ka<end){av=${aRead};}`}
                a[index]=av;
                let col=${bCol};let kb=${bK};var bv=vec4f(0.0);
                ${n % 32 === 0 && k % 32 === 0 && split % 32 === 0 ? `bv=${bRead};` : `if(col<${n}u && kb<end){bv=${bRead};}`}
                b[index]=bv;
            }
            workgroupBarrier();
            ${
                transposeRight
                    ? `
                for(var kk=0u;kk<8u;kk++){
                    let b0=b[(lc*4u)*8u+kk];let b1=b[(lc*4u+1u)*8u+kk];let b2=b[(lc*4u+2u)*8u+kk];let b3=b[(lc*4u+3u)*8u+kk];
                    ${Array.from({ length: 4 }, (_, r) => `let av${r}=a[(lr*4u+${r}u)*8u+kk];acc${r}+=vec4f(dot(av${r},b0),dot(av${r},b1),dot(av${r},b2),dot(av${r},b3));`).join("\n")}
                }
            `
                    : transposeLeft
                      ? `
                for(var kk=0u;kk<32u;kk++){
                    let av=a[kk*8u+lr];let bv=b[kk*8u+lc];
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
        ${Array.from({ length: 4 }, (_, r) => `{let row=rowBase+lr*4u+${r}u;let col=colBase+lc*4u;if(row<${m}u && col<${n}u){let value=acc${r};${store}}}`).join("\n")}
    }`,
        64,
    ).$uses({ a, b, bound, swish4, swishDerivative4 });
    return { kernel, count: tiles * Math.ceil(k / split) * 128 };
}
