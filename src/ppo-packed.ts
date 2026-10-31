import tgpu from "typegpu";
import * as d from "typegpu/data";
import { swish4, swishDerivative4 } from "./math";
import { rawCompute } from "./ppo-kernels";
import { type PackedTile, packedTiles } from "./ppo-tiles";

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

/** Vector loads and an explicitly unrolled 2D register block per invocation. */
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
    tile?: PackedTile;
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
    const tile = options.tile ?? packedTiles[0];
    const { m: tm, n: tn, k: tk, rows } = tile;
    const avectors = tk / 4,
        bvectors = tn / 4,
        rowVectors = tm / 4;
    const threads = (tm / rows) * bvectors;
    const split = options.split ?? k,
        columns = Math.ceil(n / tn),
        tiles = Math.ceil(m / tm) * columns;
    const a = tgpu.workgroupVar(d.arrayOf(d.vec4f, (tm * tk) / 4));
    const b = tgpu.workgroupVar(d.arrayOf(d.vec4f, (tn * tk) / 4));
    const aRow = transposeLeft ? `rowBase+(index%${rowVectors}u)*4u` : `rowBase+index/${avectors}u`;
    const aK = transposeLeft ? `base+index/${rowVectors}u` : `base+(index%${avectors}u)*4u`;
    const bCol = transposeRight ? `colBase+index/${avectors}u` : `colBase+(index%${bvectors}u)*4u`;
    const bK = transposeRight ? `base+(index%${avectors}u)*4u` : `base+index/${bvectors}u`;
    const aRead = packedRead(
        leftOffset,
        transposeLeft ? `ka*${leftStride}u+row` : `row*${leftStride}u+ka`,
    );
    const bRead = packedRead(
        rightOffset,
        transposeRight ? `col*${rightStride}u+kb` : `kb*${rightStride}u+col`,
    );
    const swizzle = transposeRight && tile.transpose === "swizzle";
    const bIndex = swizzle
        ? `(index/${avectors}u)*${avectors}u+((index%${avectors}u)^((index/${avectors * 4}u)%${avectors}u))`
        : "index";
    const kernel = rawCompute(
        `{
        let local=localId;let group=groupId.x;let part=group/${tiles}u;let tile=group%${tiles}u;
        let rowBase=(tile/${columns}u)*${tm}u;let colBase=(tile%${columns}u)*${tn}u;
        let lr=local/${bvectors}u;let lc=local%${bvectors}u;
        let end=min((part+1u)*${split}u,${k}u);
        ${options.biasStore ? "var bias=vec4f(0.0);" : ""}
        ${Array.from({ length: rows }, (_, r) => `var acc${r}=vec4f(0.0);`).join("\n")}
        for(var base=part*${split}u;base<end;base+=${tk}u){
            for(var index=local;index<${(tm * tk) / 4}u;index+=${threads}u){
                let row=${aRow};let ka=${aK};var av=vec4f(0.0);
                ${m % tm === 0 && k % tk === 0 && split % tk === 0 ? `av=${aRead};` : `if(row<${m}u && ka<end){av=${aRead};}`}
                a[index]=av;
            }
            for(var index=local;index<${(tn * tk) / 4}u;index+=${threads}u){
                let col=${bCol};let kb=${bK};var bv=vec4f(0.0);
                ${n % tn === 0 && k % tk === 0 && split % tk === 0 ? `bv=${bRead};` : `if(col<${n}u && kb<end){bv=${bRead};}`}
                b[${bIndex}]=bv;
            }
            workgroupBarrier();
            ${
                transposeRight
                    ? `
                for(var kk=0u;kk<${avectors}u;kk++){
                    let bk=${swizzle ? `kk^(lc%${avectors}u)` : "kk"};
                    let b0=b[(lc*4u)*${avectors}u+bk];let b1=b[(lc*4u+1u)*${avectors}u+bk];let b2=b[(lc*4u+2u)*${avectors}u+bk];let b3=b[(lc*4u+3u)*${avectors}u+bk];
                    ${swizzle ? "let bx=vec4f(b0.x,b1.x,b2.x,b3.x);let by=vec4f(b0.y,b1.y,b2.y,b3.y);let bz=vec4f(b0.z,b1.z,b2.z,b3.z);let bw=vec4f(b0.w,b1.w,b2.w,b3.w);" : ""}
                    ${Array.from({ length: rows }, (_, r) => `let av${r}=a[(lr*${rows}u+${r}u)*${avectors}u+kk];${swizzle ? `acc${r}=fma(vec4f(av${r}.x),bx,acc${r});acc${r}=fma(vec4f(av${r}.y),by,acc${r});acc${r}=fma(vec4f(av${r}.z),bz,acc${r});acc${r}=fma(vec4f(av${r}.w),bw,acc${r});` : `acc${r}+=vec4f(dot(av${r},b0),dot(av${r},b1),dot(av${r},b2),dot(av${r},b3));`}`).join("\n")}
                }
            `
                    : transposeLeft
                      ? `
                for(var kk=0u;kk<${tk}u;kk++){
                    let bv=b[kk*${bvectors}u+lc];
                    ${options.biasStore ? "if(rowBase==0u && lr==0u){bias+=bv;}" : ""}
                    ${Array.from({ length: rows / 4 }, (_, r) => `let av${r}=a[kk*${rowVectors}u+lr*${rows / 4}u+${r}u];${["x", "y", "z", "w"].map((c, i) => `acc${r * 4 + i}=fma(vec4f(av${r}.${c}),bv,acc${r * 4 + i});`).join("")}`).join("\n")}
                }
            `
                      : `
                for(var kk=0u;kk<${avectors}u;kk++){
                    let b0=b[(kk*4u)*${bvectors}u+lc];let b1=b[(kk*4u+1u)*${bvectors}u+lc];let b2=b[(kk*4u+2u)*${bvectors}u+lc];let b3=b[(kk*4u+3u)*${bvectors}u+lc];
                    ${Array.from({ length: rows }, (_, r) => `let av${r}=a[(lr*${rows}u+${r}u)*${avectors}u+kk];${["x", "y", "z", "w"].map((c, i) => `acc${r}=fma(vec4f(av${r}.${c}),b${i},acc${r});`).join("")}`).join("\n")}
                }
            `
            }
            workgroupBarrier();
        }
        ${options.biasStore ? `if(rowBase==0u && lr==0u){let col=colBase+lc*4u;if(col<${n}u){let value=bias;${options.biasStore}}}` : ""}
        ${Array.from({ length: rows }, (_, r) => `{let row=rowBase+lr*${rows}u+${r}u;let col=colBase+lc*4u;if(row<${m}u && col<${n}u){let value=acc${r};${store}}}`).join("\n")}
    }`,
        threads,
    ).$uses({ a, b, bound, swish4, swishDerivative4 });
    return { kernel, count: tiles * Math.ceil(k / split) * 128 };
}
