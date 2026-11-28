"""Fast vectorized PTX elementwise kernels replacing GLSL ops.comp:
- downsample2x_e4m3: 2D grid (zero div/mod), 16 channels/thread, 2x 16-byte f16 loads per source pixel,
  exact ((a+b)+(c+d))*0.25 in f16x2, hardware cvt.rn.satfinite.e4m3x2, coalesced 16-byte E4 store.
- upsample_residual_e4m3: 2D grid over low-res pixels (each thread processes a 2x2 high-res block,
  reusing 16 channels of projected f16 & scale across all 4 output pixels -> 4x fewer projected/scale loads!),
  exact bit-identical f32 mul + add + round_f16 + E4 (and optional dual F16), coalesced 16-byte stores.

python ops_e4m3.py downsample2x|upsample_residual out.ptx
"""
import sys
from ptxgen import Ptx
from swin import *

THREADS = 128


def generate_downsample2x():
    name = "downsample2x_e4m3"
    p = Ptx()
    p.lines.append(f"// threads {THREADS}")
    params = [("u64", "pIn16"), ("u64", "pOut8"), ("u32", "channels"), ("u32", "inWidth"), ("u32", "inHeight"),
              ("u32", "outWidth"), ("u32", "outHeight"), ("u32", "cShift")]
    p.entry(name, params, 0, THREADS)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}
    tid = p.special("tid.x"); bx = p.special("ctaid.x"); oy = p.special("ctaid.y")
    idx = p.add32(p.shl32(bx, 7), tid)
    cShift = P["cShift"]
    cMask = p.sub32(p.shl32(p.imm32(1), cShift), p.imm32(1))
    ox = p.reg("b32"); p.emit(f"shr.u32 {ox}, {idx}, {cShift};")
    chunk = p.and32(idx, cMask)
    pOut = p.setp("ge.u32", ox, P["outWidth"])
    endL = p.label("END")
    p.emit(f"@{pOut} bra {endL};")

    sx = p.shl32(ox, 1); sy = p.shl32(oy, 1)
    pxOk = p.setp("lt.u32", p.add32(sx, 1), P["inWidth"])
    pyOk = p.setp("lt.u32", p.add32(sy, 1), P["inHeight"])
    inOk = p.reg("pred"); p.emit(f"and.pred {inOk}, {pxOk}, {pyOk};")

    pxBytes = p.shl32(P["channels"], 1)           # channels * 2 bytes (f16)
    rowBytes = p.mul32(P["inWidth"], pxBytes)
    off00 = p.add32(p.mul32(sy, rowBytes), p.add32(p.mul32(sx, pxBytes), p.shl32(chunk, 5)))
    a00 = p.add64(P["pIn16"], p.widen(off00))
    a10 = p.add64(a00, p.widen(pxBytes))
    a01 = p.add64(a00, p.widen(rowBytes))
    a11 = p.add64(a01, p.widen(pxBytes))

    def load8_f16x2(addr):
        w = []
        for k in range(2):
            r = p.regs("b32", 4)
            for x in r: p.emit(f"mov.b32 {x}, 0;")
            p.emit(f"@{inOk} ld.global.nc.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}+{16 * k}];")
            w += r
        return w

    w00 = load8_f16x2(a00); w10 = load8_f16x2(a10)
    w01 = load8_f16x2(a01); w11 = load8_f16x2(a11)
    quarter = imm(p, "0x34003400")
    zero = imm(p, 0)
    codes = []
    for i in range(8):
        top = hadd2(p, w00[i], w10[i])
        bot = hadd2(p, w01[i], w11[i])
        s = hadd2(p, top, bot)
        v = hmul2(p, s, quarter)
        codes.append(cvt_e4x2(p, nanzero(p, v, zero)))
    outW = [pack16(p, codes[2 * i], codes[2 * i + 1]) for i in range(4)]
    outOff = p.add32(p.mul32(p.mad32(oy, P["outWidth"], ox), P["channels"]), p.shl32(chunk, 4))
    p.emit(f"st.global.v4.b32 [{p.add64(P['pOut8'], p.widen(outOff))}], {{{outW[0]}, {outW[1]}, {outW[2]}, {outW[3]}}};")
    p.emit(f"{endL}:")
    p.emit("ret;")
    return name, p.finish()


def generate_upsample_residual():
    name = "upsample_residual_e4m3"
    p = Ptx()
    p.lines.append(f"// threads {THREADS}")
    params = [("u64", "pProj16"), ("u64", "pSkip8"), ("u64", "pAux"), ("u64", "pOut8"), ("u64", "pOut16"),
              ("u32", "channels"), ("u32", "inWidth"), ("u32", "inHeight"), ("u32", "outWidth"), ("u32", "outHeight"),
              ("u32", "auxHalfOff"), ("u32", "dual"), ("u32", "cShift")]
    p.entry(name, params, 0, THREADS)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}
    tid = p.special("tid.x"); bx = p.special("ctaid.x"); iy = p.special("ctaid.y")
    idx = p.add32(p.shl32(bx, 7), tid)
    cShift = P["cShift"]
    cMask = p.sub32(p.shl32(p.imm32(1), cShift), p.imm32(1))
    ix = p.reg("b32"); p.emit(f"shr.u32 {ix}, {idx}, {cShift};")
    chunk = p.and32(idx, cMask)
    pOut = p.setp("ge.u32", ix, P["inWidth"])
    endL = p.label("END")
    p.emit(f"@{pOut} bra {endL};")

    # Load 16 f16 projected values (reused across all 4 output pixels of the 2x2 block!)
    projOff = p.add32(p.shl32(p.mul32(p.mad32(iy, P["inWidth"], ix), P["channels"]), 1), p.shl32(chunk, 5))
    projAddr = p.add64(P["pProj16"], p.widen(projOff))
    projF = []
    for k in range(2):
        r = p.regs("b32", 4)
        p.emit(f"ld.global.nc.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{projAddr}+{16 * k}];")
        for w in r:
            lo, hi = unpack16(p, w)
            flo = p.reg("f32"); fhi = p.reg("f32")
            p.emit(f"cvt.f32.f16 {flo}, {lo}; cvt.f32.f16 {fhi}, {hi};")
            projF.extend([flo, fhi])

    # Load 16 f16 scales (b16 handles any 2-byte aux alignment, L1-cached across all threads)
    auxAddr = p.add64(P["pAux"], p.widen(p.shl32(p.add32(P["auxHalfOff"], p.shl32(chunk, 4)), 1)))
    scaleF = []
    for i in range(16):
        hb = p.reg("b16"); hf = p.reg("f16"); f = p.reg("f32")
        p.emit(f"ld.global.nc.b16 {hb}, [{auxAddr}+{2 * i}]; mov.b16 {hf}, {hb}; cvt.f32.f16 {f}, {hf};")
        scaleF.append(f)

    zero = imm(p, 0)
    pDual = p.setp("ne.u32", P["dual"], 0)
    ox0 = p.shl32(ix, 1); oy0 = p.shl32(iy, 1)
    chOff = p.shl32(chunk, 4)

    for dy in range(2):
        oy = p.add32(oy0, dy) if dy else oy0
        yOk = p.setp("lt.u32", oy, P["outHeight"])
        rowBase = p.mul32(oy, P["outWidth"])
        for dx in range(2):
            ox = p.add32(ox0, dx) if dx else ox0
            xOk = p.setp("lt.u32", ox, P["outWidth"])
            ok = p.reg("pred"); p.emit(f"and.pred {ok}, {xOk}, {yOk};")
            off8 = p.add32(p.mul32(p.add32(rowBase, ox), P["channels"]), chOff)
            sk = p.regs("b32", 4)
            for x in sk: p.emit(f"mov.b32 {x}, 0;")
            p.emit(f"@{ok} ld.global.nc.v4.b32 {{{sk[0]}, {sk[1]}, {sk[2]}, {sk[3]}}}, [{p.add64(P['pSkip8'], p.widen(off8))}];")
            halves = []
            e4s = []
            for wIdx in range(4):
                lo16 = p.reg("b16"); hi16 = p.reg("b16")
                p.emit(f"mov.b32 {{{lo16}, {hi16}}}, {sk[wIdx]};")
                for pIdx, h16 in enumerate((lo16, hi16)):
                    f16p = e4x2_to_f16x2(p, h16)
                    sl, sh = unpack16(p, f16p)
                    fsl = p.reg("f32"); fsh = p.reg("f32")
                    p.emit(f"cvt.f32.f16 {fsl}, {sl}; cvt.f32.f16 {fsh}, {sh};")
                    c0 = 4 * wIdx + 2 * pIdx
                    # Match GLSL `precise float sum = projected[i] + skip[i] * scale[i]; roundF16(sum);`
                    pl = p.reg("f32"); ph = p.reg("f32")
                    p.emit(f"mul.rn.f32 {pl}, {fsl}, {scaleF[c0]}; mul.rn.f32 {ph}, {fsh}, {scaleF[c0 + 1]};")
                    p.emit(f"add.rn.f32 {pl}, {projF[c0]}, {pl}; add.rn.f32 {ph}, {projF[c0 + 1]}, {ph};")
                    hv = p.reg("b32"); p.emit(f"cvt.rn.f16x2.f32 {hv}, {ph}, {pl};")
                    halves.append(hv)
                    e4s.append(cvt_e4x2(p, nanzero(p, hv, zero)))
            out8 = [pack16(p, e4s[2 * i], e4s[2 * i + 1]) for i in range(4)]
            p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pOut8'], p.widen(off8))}], {{{out8[0]}, {out8[1]}, {out8[2]}, {out8[3]}}};")
            okDual = p.reg("pred"); p.emit(f"and.pred {okDual}, {ok}, {pDual};")
            addr16 = p.add64(P["pOut16"], p.widen(p.shl32(off8, 1)))
            p.emit(f"@{okDual} st.global.v4.b32 [{addr16}], {{{halves[0]}, {halves[1]}, {halves[2]}, {halves[3]}}};")
            p.emit(f"@{okDual} st.global.v4.b32 [{addr16}+16], {{{halves[4]}, {halves[5]}, {halves[6]}, {halves[7]}}};")

    p.emit(f"{endL}:")
    p.emit("ret;")
    return name, p.finish()


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "downsample2x":
        name, text = generate_downsample2x()
    elif mode == "upsample_residual":
        name, text = generate_upsample_residual()
    else:
        raise SystemExit(f"unknown mode {mode}")
    with open(out, "w", newline="\n") as f:
        f.write(text)
    print(name)
