"""Exact FP8 GEMM with block epilogues in PTX (expert-stage / N=32 & N=64 shapes).

2 warps (64 threads), MT=2 (32 rows/warp), BM=64, BN=64 (or BN=32 for N=32 transitions):
- Halves B ldmatrix.x4 per output element (4 MMAs per ldmatrix.x4).
- Zero SMEM overhead for residual seeding (direct L1-cached ld.global.nc.b16 overlapping prologue cp.async).
- Sequential F16 / E4 epilogue staging keeps SMEM <= 12 KB (6-8 CTAs/SM).
- cp.async.cg.shared.global.L2::256B + skips chaining div.u32 & epilogue bar.sync when unchained.

python gemm2_e4m3.py <K> <flags> out.ptx [maxregs] [stages] [BN]
  flags: RES=1 SILU=2 E4=4 F16=8
"""
import sys
from ptxgen import Ptx
from swin import *

F_RES, F_SILU, F_E4, F_F16 = 1, 2, 4, 8
THREADS = 64
WARPS = 2
BM = 64
MT = 2
STAGES = 3


def generate(K, flags, max_regs=None, stagesWanted=STAGES, BN=64):
    assert K % 32 == 0 and BN in (32, 64)
    steps = K // 32
    stages = min(stagesWanted, steps)
    NT = BN // 8
    STAGE_BYTES = (BM + BN) * 32
    res, siluF, outE4, outF16 = bool(flags & F_RES), bool(flags & F_SILU), bool(flags & F_E4), bool(flags & F_F16)
    assert outE4 or outF16
    name = f"gemm2_e4m3_K{K}_f{flags}" + (f"_n{BN}" if BN != 64 else "")
    epilogue_bytes = max(BM * BN * 2 if outF16 else 0, BM * BN if outE4 else 0)
    shared_bytes = max(stages * STAGE_BYTES, epilogue_bytes)
    p = Ptx()
    p.lines.append(f"// threads {THREADS}")
    params = [("u64", "pA"), ("u64", "pW"), ("u64", "pRes"), ("u64", "pAux"), ("u64", "pOut"), ("u64", "pOut16"),
              ("u32", "rows"), ("u32", "inputStride"), ("u32", "inputColumnBase"), ("u32", "Nmatrix"),
              ("u32", "weightColumnOffset"), ("u32", "outputStride"), ("u32", "outputColumnOffset"), ("u32", "auxHalfOffset"),
              ("u64", "pWaitRows"), ("u32", "waitExpected"), ("u32", "waitShiftY"), ("u64", "pSignal"), ("u32", "width"),
              ("u64", "pWaitBands"), ("u32", "waitMul"), ("u32", "waitGroupRows"), ("u64", "pError")]
    p.entry(name, params, shared_bytes, THREADS, max_regs)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}
    tid = p.special("tid.x"); colGroup = p.special("ctaid.x"); rowGroup = p.special("ctaid.y")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    zero = imm(p, 0)
    blockRow = p.shl32(rowGroup, 6)
    colBase = p.shl32(colGroup, BN.bit_length() - 1)
    rowsMinus1 = p.sub32(P["rows"], 1)
    cp_op = "cp.async.cg.shared.global.L2::256B"

    # ---- chaining: skip div.u32 completely when unchained!
    pWaitRowsOn = p.setp("ne.u64", P["pWaitRows"], 0)
    pWaitBandsOn = p.setp("ne.u64", P["pWaitBands"], 0)
    pSignalOn = p.setp("ne.u64", P["pSignal"], 0)
    pAnyChain = p.reg("pred"); p.emit(f"or.pred {pAnyChain}, {pWaitRowsOn}, {pWaitBandsOn}; or.pred {pAnyChain}, {pAnyChain}, {pSignalOn};")
    bandFirst = p.reg("b32"); bandLast = p.reg("b32")
    p.emit(f"mov.u32 {bandFirst}, 0; mov.u32 {bandLast}, 0;")
    skipChainIn = p.label("NOCHAININ")
    p.emit(f"@!{pAnyChain} bra.uni {skipChainIn};")
    rowLast = p.add32(blockRow, p.imm32(BM - 1))
    rowLast = p.selp32(p.setp("gt.u32", rowLast, rowsMinus1), rowsMinus1, rowLast)
    yFirst = p.reg("b32"); p.emit(f"div.u32 {yFirst}, {blockRow}, {P['width']};")
    yLast = p.reg("b32"); p.emit(f"div.u32 {yLast}, {rowLast}, {P['width']};")
    wy0 = p.shr32(p.add32(yFirst, P["waitShiftY"]), 3); wy1 = p.shr32(p.add32(yLast, P["waitShiftY"]), 3)
    sync_wait(p, P["pWaitRows"], wy0, wy1, P["waitExpected"], lane, pWaitRowsOn, warp, error64=P["pError"])
    p.emit(f"shr.u32 {bandFirst}, {yFirst}, 3; shr.u32 {bandLast}, {yLast}, 3;")
    sync_wait(p, P["pWaitBands"], bandFirst, bandLast, lambda b: band_expected(p, b, P["width"], P["rows"], P["waitMul"], P["waitGroupRows"]), lane, pWaitBandsOn, warp, error64=P["pError"])
    p.emit(f"{skipChainIn}:")

    # ---- cp.async descriptors: A (128 chunks = 2/thread) + B (2*BN chunks = 2/thread for BN=64, 1/thread for BN=32)
    aCopies = []
    for i in range(BM * 2 // THREADS):
        c = p.add32(tid, i * THREADS)
        row = p.shr32(c, 1); chunk = p.and32(c, 1)
        pch = p.xor32(chunk, p.and32(p.shr32(row, 2), 1))
        dst = p.add32(smem, p.add32(p.shl32(row, 5), p.shl32(pch, 4)))
        gRow = p.add32(blockRow, row)
        gRowC = p.selp32(p.setp("lt.u32", gRow, P["rows"]), gRow, rowsMinus1)
        src = p.add64(P["pA"], p.widen(p.add32(p.mul32(gRowC, P["inputStride"]), p.add32(P["inputColumnBase"], p.shl32(chunk, 4)))))
        aCopies.append((dst, src))

    wStep64 = p.widen(p.shl32(P["Nmatrix"], 5))
    bCopies = []
    for i in range(BN * 2 // THREADS):
        c = p.add32(tid, i * THREADS)
        n = p.shr32(c, 1); chunk = p.and32(c, 1)
        pch = p.xor32(chunk, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(smem, p.add32(p.imm32(BM * 32), p.add32(p.shl32(n, 5), p.shl32(pch, 4))))
        wRow = p.add32(P["weightColumnOffset"], p.add32(colBase, n))
        src = p.add64(P["pW"], p.widen(p.add32(p.shl32(wRow, 5), p.shl32(chunk, 4))))
        r = p.reg("b64"); p.emit(f"mov.b64 {r}, {src};")
        bCopies.append((dst, r))

    def issue_stage(slot, stepIdx):
        off = slot * STAGE_BYTES
        for dst, src in aCopies:
            p.emit(f"{cp_op} [{dst}+{off}], [{src}+{32 * stepIdx}], 16;")
        for dst, ptr in bCopies:
            p.emit(f"{cp_op} [{dst}+{off}], [{ptr}], 16;")
            if steps > 1:
                p.emit(f"add.u64 {ptr}, {ptr}, {wStep64};")
        p.emit("cp.async.commit_group;")

    # Prologue: start stage copies first so residual loads overlap with stage 0 latency
    for s in range(max(stages - 1, 1)):
        issue_stage(s, s)

    # ldmatrix lane addressing: warp owns 32 rows (m=0: warp*32+0..15, m=1: warp*32+16..31)
    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPch = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLane = p.add32(smem, p.add32(p.shl32(p.add32(aRowL, p.shl32(warp, 5)), 5), p.shl32(aPch, 4)))
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPch = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLane = p.add32(smem, p.add32(p.imm32(BM * 32), p.add32(p.shl32(bNL, 5), p.shl32(bPch, 4))))

    # Residual seeding directly from L1-cached global memory (overlapped with prologue cp.async)
    if res:
        auxAddr = p.add64(P["pAux"], p.widen(p.shl32(p.add32(P["auxHalfOffset"], p.add32(colBase, p.shl32(t, 1))), 1)))
        scales = []
        for j in range(NT):
            r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{auxAddr}+{16 * j}];"); scales.append(r)
        resCol = p.add32(P["outputColumnOffset"], p.add32(colBase, p.shl32(t, 1)))
        resCodes = {}
        for m in range(MT):
            for h in range(2):
                gRow = p.add32(blockRow, p.add32(p.shl32(warp, 5), p.add32(g, p.imm32(16 * m + 8 * h))))
                ok = p.setp("lt.u32", gRow, P["rows"])
                rowAddr = p.add64(P["pRes"], p.widen(p.add32(p.mul32(gRow, P["outputStride"]), resCol)))
                for j in range(NT):
                    hc = p.reg("b16"); p.emit(f"mov.b16 {hc}, 0;")
                    p.emit(f"@{ok} ld.global.nc.b16 {hc}, [{rowAddr}+{8 * j}];")
                    resCodes[m, j, h] = hc
        acc = [[[hmul2(p, e4x2_to_f16x2(p, resCodes[m, j, h]), scales[j]) for h in range(2)] for j in range(NT)] for m in range(MT)]
    else:
        acc = [[zero_tile(p) for _ in range(NT)] for _ in range(MT)]

    # Main K loop with software-pipelined B ldmatrix and MT=2 reuse
    for step in range(steps):
        slot = step % stages
        p.emit(f"cp.async.wait_group {max(stages - 2, 0)};")
        p.emit("bar.sync 0;")
        if stages > 1:
            j = step + stages - 1
            if j < steps: issue_stage(j % stages, j)
            else: p.emit("cp.async.commit_group;")
        off = slot * STAGE_BYTES
        A = [ldm4(p, f"{aLane}+{off + 512 * m}") for m in range(MT)]
        B = ldm4(p, f"{bLane}+{off}")
        for i2 in range(NT // 2):
            if i2 + 1 < NT // 2:
                Bn = ldm4(p, f"{bLane}+{off + 512 * (i2 + 1)}")
            for m in range(MT):
                mma_e4(p, acc[m][2 * i2], A[m], (B[0], B[1]), acc[m][2 * i2])
                mma_e4(p, acc[m][2 * i2 + 1], A[m], (B[2], B[3]), acc[m][2 * i2 + 1])
            if i2 + 1 < NT // 2:
                B = Bn

    # ---- Epilogue
    if siluF:
        k = SiluConsts(p)
        for m in range(MT):
            for j in range(NT):
                for h in range(2):
                    acc[m][j][h] = silu(p, acc[m][j][h], k)

    p.emit("bar.sync 0;")
    if outF16:
        rowShift = (BN * 2).bit_length() - 1       # 128->7, 64->6
        chunksPerRow = (BN * 2) // 16              # 8 for BN=64, 4 for BN=32
        cprShift = chunksPerRow.bit_length() - 1
        for m in range(MT):
            for h in range(2):
                rowL = p.add32(p.shl32(warp, 5), p.add32(g, p.imm32(16 * m + 8 * h)))
                rowOff = p.add32(smem, p.add32(p.shl32(rowL, rowShift), p.shl32(t, 2)))
                for j in range(NT):
                    p.emit(f"st.shared.b32 [{rowOff}+{16 * j}], {acc[m][j][h]};")
        p.emit("bar.sync 0;")
        for i in range(BM * chunksPerRow // THREADS):
            c = p.add32(tid, i * THREADS)
            row = p.shr32(c, cprShift); chunk = p.and32(c, chunksPerRow - 1)
            gRow = p.add32(blockRow, row)
            ok = p.setp("lt.u32", gRow, P["rows"])
            r = p.regs("b32", 4)
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{p.add32(smem, p.add32(p.shl32(row, rowShift), p.shl32(chunk, 4)))}];")
            gOff = p.add32(p.mul32(gRow, P["outputStride"]), p.add32(P["outputColumnOffset"], p.add32(colBase, p.shl32(chunk, 3))))
            p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pOut16'], p.widen(p.shl32(gOff, 1)))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
        if outE4:
            p.emit("bar.sync 0;")

    if outE4:
        rowShift = BN.bit_length() - 1             # 64->6, 32->5
        chunksPerRow = BN // 16                    # 4 for BN=64, 2 for BN=32
        cprShift = chunksPerRow.bit_length() - 1
        for m in range(MT):
            for h in range(2):
                rowL = p.add32(p.shl32(warp, 5), p.add32(g, p.imm32(16 * m + 8 * h)))
                rowOff = p.add32(smem, p.add32(p.shl32(rowL, rowShift), p.shl32(t, 1)))
                for j in range(NT):
                    hc = cvt_e4x2(p, nanzero(p, acc[m][j][h], zero))
                    p.emit(f"st.shared.b16 [{rowOff}+{8 * j}], {hc};")
        p.emit("bar.sync 0;")
        for i in range(BM * chunksPerRow // THREADS):
            c = p.add32(tid, i * THREADS)
            row = p.shr32(c, cprShift); chunk = p.and32(c, chunksPerRow - 1)
            gRow = p.add32(blockRow, row)
            ok = p.setp("lt.u32", gRow, P["rows"])
            r = p.regs("b32", 4)
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{p.add32(smem, p.add32(p.shl32(row, rowShift), p.shl32(chunk, 4)))}];")
            gOff = p.add32(p.mul32(gRow, P["outputStride"]), p.add32(P["outputColumnOffset"], p.add32(colBase, p.shl32(chunk, 4))))
            p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pOut'], p.widen(gOff))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    # Skip fence + bar.sync completely when unchained!
    sigDone = p.label("SIGDONE")
    p.emit(f"@!{pSignalOn} bra.uni {sigDone};")
    p.emit("fence.acq_rel.gpu;")
    p.emit("bar.sync 0;")
    pT0 = p.setp("eq.u32", tid, 0)
    bIter = p.reg("b32"); p.emit(f"mov.u32 {bIter}, {bandFirst};")
    sigLoop = p.label("SIG")
    p.emit(f"@!{pT0} bra {sigDone};")
    p.emit(f"{sigLoop}:")
    sigAddr = p.add64(P["pSignal"], p.widen(p.shl32(bIter, 2)))
    p.emit(f"red.release.gpu.global.add.u32 [{sigAddr}], 1;")
    p.emit(f"add.u32 {bIter}, {bIter}, 1;")
    p.emit(f"@{p.setp('le.u32', bIter, bandLast)} bra {sigLoop};")
    p.emit(f"{sigDone}:")
    p.emit("ret;")
    return name, p.finish()


if __name__ == "__main__":
    K, flags, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    max_regs = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) else None
    stagesWanted = int(sys.argv[5]) if len(sys.argv) > 5 else STAGES
    bn = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    name, text = generate(K, flags, max_regs, stagesWanted, bn)
    open(out, "w").write(text)
    print(name)
