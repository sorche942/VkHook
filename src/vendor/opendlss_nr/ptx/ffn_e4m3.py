"""MT=2 Expert FFN + W3 (+ optional deferred proj) in PTX for Ada SM89 / Blackwell SM120.

Each warp computes MT=2 16-row tiles (32 rows/warp) for one expert/column-group:
- Cuts ALL weight ldmatrix (W1, W2, W3, Wproj) by 50%.
- Halves warps per CTA (C=64: 4 warps, C=128: 8 warps, C=256: 16 warps for 64 rows), eliminating register spills
  at .maxnreg 128 on C=128 and C=256 while maintaining 4/2/1 CTAs/SM occupancy.
- Software-pipelined B ldmatrix + cp.async.cg.shared.global.L2::256B.
- Power-of-2 shift/mask store_tile and skips chaining div.u32 completely when unchained.

python ffn_e4m3.py <C> <rowTiles> out.ptx [maxregs] [proj] [mt]
"""
import sys
from ptxgen import Ptx
from swin import *

HIDDEN = 128


def generate(C, rowt, max_regs=None, proj=False, mt=2):
    assert rowt % mt == 0
    E = C // 32
    steps = C // 32
    row_warps = rowt // mt
    warps = E * row_warps
    threads = 32 * warps
    rowsPerWg = 16 * rowt
    stageBytes = E * 4096 + rowsPerWg * 32   # W1 tiles [E][128][32] + A tile [rowsPerWg][32]
    A_OFF = E * 4096
    RING = 0
    NARROW = 2 * stageBytes
    narrowStride = C + 16
    sharedBytes = NARROW + rowsPerWg * narrowStride
    w3StageBytes = C * 32
    wpStageBytes = C * 32 + rowsPerWg * 32
    assert 2 * wpStageBytes <= stageBytes
    name = f"ffn_e4m3_C{C}_R{rowt}" + ("_proj" if proj else "")
    p = Ptx()
    p.lines.append(f"// threads {threads}")
    params = [("u64", "pA"), ("u64", "pW1"), ("u64", "pW2"), ("u64", "pW3"), ("u64", "pAux"), ("u64", "pOut"),
              ("u32", "rows"), ("u32", "auxHalfOffset"),
              ("u64", "pAtt"), ("u64", "pFfnPrev"), ("u64", "pWproj"), ("u32", "auxAttnHalf"), ("u64", "pAuxPrev"),
              ("u64", "pStateOut"), ("u32", "storeState"),
              ("u64", "pWaitRows"), ("u32", "waitExpected"), ("u32", "waitShiftY"), ("u64", "pWaitBands"), ("u64", "pSignal"),
              ("u32", "width"), ("u32", "waitMul"), ("u32", "waitGroupRows"), ("u64", "pError")]
    p.entry(name, params, sharedBytes, threads, max_regs, dynamic_shared=True)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}
    tid = p.special("tid.x"); ctaid = p.special("ctaid.x")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    e = p.reg("b32"); q = p.reg("b32")
    if row_warps == 1:
        p.emit(f"mov.u32 {e}, {warp}; mov.u32 {q}, 0;")
    elif row_warps & (row_warps - 1) == 0:
        p.emit(f"shr.u32 {e}, {warp}, {row_warps.bit_length() - 1}; and.b32 {q}, {warp}, {row_warps - 1};")
    else:
        p.emit(f"div.u32 {e}, {warp}, {row_warps}; rem.u32 {q}, {warp}, {row_warps};")
    blockRow = p.mul32(ctaid, rowsPerWg)
    rowsMinus1 = p.sub32(P["rows"], 1)
    stgAddr = [p.add32(smem, RING + s * stageBytes) for s in range(2)]

    # ---- chaining waits: skip div.u32 completely when unchained
    pWaitRowsOn = p.setp("ne.u64", P["pWaitRows"], 0)
    pWaitBandsOn = p.setp("ne.u64", P["pWaitBands"], 0)
    pSignalOn = p.setp("ne.u64", P["pSignal"], 0)
    pAnyChain = p.reg("pred"); p.emit(f"or.pred {pAnyChain}, {pWaitRowsOn}, {pWaitBandsOn}; or.pred {pAnyChain}, {pAnyChain}, {pSignalOn};")
    b0 = p.reg("b32"); b1 = p.reg("b32")
    p.emit(f"mov.u32 {b0}, 0; mov.u32 {b1}, 0;")
    skipChainIn = p.label("NOCHAININ")
    p.emit(f"@!{pAnyChain} bra.uni {skipChainIn};")
    rowLast = p.add32(blockRow, p.imm32(rowsPerWg - 1))
    rowLast = p.selp32(p.setp("gt.u32", rowLast, rowsMinus1), rowsMinus1, rowLast)
    yFirst = p.reg("b32"); p.emit(f"div.u32 {yFirst}, {blockRow}, {P['width']};")
    yLast = p.reg("b32"); p.emit(f"div.u32 {yLast}, {rowLast}, {P['width']};")
    wy0 = p.shr32(p.add32(yFirst, P["waitShiftY"]), 3); wy1 = p.shr32(p.add32(yLast, P["waitShiftY"]), 3)
    sync_wait(p, P["pWaitRows"], wy0, wy1, P["waitExpected"], lane, pWaitRowsOn, warp, error64=P["pError"])
    p.emit(f"shr.u32 {b0}, {yFirst}, 3; shr.u32 {b1}, {yLast}, 3;")
    sync_wait(p, P["pWaitBands"], b0, b1, lambda b: band_expected(p, b, P["width"], P["rows"], P["waitMul"], P["waitGroupRows"]), lane, pWaitBandsOn, warp, error64=P["pError"])
    p.emit(f"{skipChainIn}:")

    cp_op = "cp.async.cg.shared.global.L2::256B"

    # ---- W1 ring copies: E * 256 chunks per stage
    w1Copies = []
    copiesPerThread = (256 * E + threads - 1) // threads
    copyExact = copiesPerThread * threads == 256 * E
    w1Preds = []
    for i in range(copiesPerThread):
        c = p.add32(tid, i * threads)
        w1Preds.append(None if copyExact else p.setp("lt.u32", c, 256 * E))
        ce = p.shr32(c, 8); cc = p.and32(c, 255)
        n = p.shr32(cc, 1); half = p.and32(cc, 1)
        pch = p.xor32(half, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(p.shl32(ce, 12), p.add32(p.shl32(n, 5), p.shl32(pch, 4)))
        src = p.add64(P["pW1"], p.widen(p.add32(p.mul32(ce, steps * 4096), p.add32(p.shl32(n, 5), p.shl32(half, 4)))))
        w1Copies.append((dst, src))

    # A tile copies: rowsPerWg * 2 chunks (16 B each)
    aChunks = rowsPerWg * 2
    aCopies = []
    for i in range((aChunks + threads - 1) // threads):
        c = p.add32(tid, i * threads)
        pv = p.setp("lt.u32", c, aChunks) if aChunks % threads else None
        aRowC = p.shr32(c, 1); aHalfC = p.and32(c, 1)
        aRowG = p.add32(blockRow, aRowC)
        aRowG = p.selp32(p.setp("lt.u32", aRowG, P["rows"]), aRowG, rowsMinus1)
        aDstOff = p.add32(p.shl32(aRowC, 5), p.shl32(p.xor32(aHalfC, p.and32(p.shr32(aRowC, 2), 1)), 4))
        aSrcOff = p.widen(p.add32(p.mul32(aRowG, C), p.shl32(aHalfC, 4)))
        aCopies.append((aDstOff, aSrcOff, pv))

    def issue_a(stageAddr, aOff, base64, step):
        for aDstOff, aSrcOff, pv in aCopies:
            saddr = p.add32(stageAddr, p.add32(aDstOff, p.imm32(aOff)))
            gaddr = p.add64(base64, p.add64(aSrcOff, p.widen(p.imm32(32 * step))))
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{saddr}], [{gaddr}], 16;")

    def issue_w1(stage, step):
        for (dst, src), pv in zip(w1Copies, w1Preds):
            saddr = p.add32(stgAddr[stage], dst)
            gaddr = p.add64(src, p.widen(p.imm32(step * 4096)))
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{saddr}], [{gaddr}], 16;")
        if not proj: issue_a(stgAddr[stage], A_OFF, P["pA"], step)
        p.emit("cp.async.commit_group;")

    def issue_w2(stage):
        for i in range(copiesPerThread):
            c = p.add32(tid, i * threads)
            pv = None if copyExact else p.setp("lt.u32", c, 256 * E)
            ce = p.shr32(c, 8); cc = p.and32(c, 255)
            row = p.shr32(cc, 1); half = p.and32(cc, 1)
            pch = p.xor32(half, p.and32(p.shr32(row, 2), 1))
            dst = p.add32(stgAddr[stage], p.add32(p.shl32(ce, 12), p.add32(p.shl32(row, 5), p.shl32(pch, 4))))
            src = p.add64(P["pW2"], p.widen(p.add32(p.shl32(ce, 12), p.add32(p.shl32(row, 5), p.shl32(half, 4)))))
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{dst}], [{src}], 16;")
        p.emit("cp.async.commit_group;")

    w3Chunks = C * 2
    w3Copies = []
    for i in range((w3Chunks + threads - 1) // threads):
        c = p.add32(tid, i * threads)
        pv = p.setp("lt.u32", c, w3Chunks) if w3Chunks % threads else None
        n = p.shr32(c, 1); half = p.and32(c, 1)
        pch = p.xor32(half, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(p.shl32(n, 5), p.shl32(pch, 4))
        src = p.add64(P["pW3"], p.widen(p.add32(p.shl32(n, 5), p.shl32(half, 4))))
        w3Copies.append((dst, src, pv))

    def issue_w3(stage, step):
        for dst, src, pv in w3Copies:
            saddr = p.add32(p.add32(smem, RING + stage * w3StageBytes), dst)
            gaddr = p.add64(src, p.widen(p.imm32(step * C * 32)))
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{saddr}], [{gaddr}], 16;")
        p.emit("cp.async.commit_group;")

    # ---- fragment addressing for MT row tiles per warp
    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPch = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLaneOff = p.add32(p.shl32(bNL, 5), p.shl32(bPch, 4))
    w1B = [p.add32(stgAddr[s], p.add32(p.shl32(e, 12), bLaneOff)) for s in range(2)]

    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    warpRowBase = p.mul32(q, 16 * mt)
    aFragOff = [p.add32(p.shl32(p.add32(aRowL, p.add32(warpRowBase, p.imm32(16 * m))), 5),
                        p.shl32(p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1)), 4)) for m in range(mt)]
    narrowBase = p.add32(smem, NARROW)
    narrowA = [p.add32(narrowBase, p.add32(p.mul32(p.add32(p.add32(warpRowBase, p.imm32(16 * m)), aRowL), narrowStride),
                                           p.shl32(aChunkL, 4))) for m in range(mt)]
    w3B = [p.add32(p.add32(smem, RING + s * w3StageBytes), p.add32(p.shl32(e, 10), bLaneOff)) for s in range(2)]

    auxAddr = p.add64(P["pAux"], p.widen(p.shl32(p.add32(P["auxHalfOffset"], p.add32(p.shl32(e, 5), p.shl32(t, 1))), 1)))
    scales = []
    for j in range(4):
        r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{auxAddr}+{16 * j}];"); scales.append(r)

    stateOut = [p.add32(narrowBase, p.add32(p.mul32(p.add32(p.add32(warpRowBase, p.imm32(16 * m)), g), narrowStride),
                                            p.add32(p.shl32(e, 5), p.shl32(t, 1)))) for m in range(mt)]

    seedRegs = []
    seedBase = []
    if not proj:
        for m in range(mt):
            sb_m = []
            for h in range(2):
                row = p.add32(p.add32(warpRowBase, p.imm32(16 * m)), p.add32(g, p.imm32(8 * h)))
                rowOff = p.add32(p.shl32(row, 5), p.add32(p.shl32(t, 1), p.imm32(A_OFF)))
                sw = p.and32(p.shr32(row, 2), 1)
                sb_m.append([p.add32(rowOff, p.shl32(p.xor32(p.imm32(c), sw), 4)) for c in range(2)])
                for j in range(4):
                    seedRegs.append((m, j, h, p.reg("b16")))
            seedBase.append(sb_m)

    chunksPerRow = C // 16
    cprShift = chunksPerRow.bit_length() - 1
    assert (1 << cprShift) == chunksPerRow

    def store_tile(dstBase):
        tot = rowsPerWg * chunksPerRow
        for i in range((tot + threads - 1) // threads):
            c = p.add32(tid, i * threads)
            pv = p.setp("lt.u32", c, tot) if tot % threads else None
            row = p.shr32(c, cprShift); chunk = p.and32(c, chunksPerRow - 1)
            gRow = p.add32(blockRow, row)
            ok = p.setp("lt.u32", gRow, P["rows"])
            if pv is not None: p.emit(f"and.pred {ok}, {ok}, {pv};")
            r = p.regs("b32", 4)
            src = p.add32(narrowBase, p.add32(p.mul32(row, narrowStride), p.shl32(chunk, 4)))
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{src}];")
            addr = p.add64(dstBase, p.widen(p.add32(p.mul32(gRow, C), p.shl32(chunk, 4))))
            p.emit(f"@{ok} st.global.v4.b32 [{addr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    w1First = 0
    if proj:
        w1First = 1
        auxAttnAddr = p.add64(P["pAuxPrev"], p.widen(p.shl32(p.add32(P["auxAttnHalf"], p.add32(p.shl32(e, 5), p.shl32(t, 1))), 1)))
        scalesAttn = []
        for j in range(4):
            r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{auxAttnAddr}+{16 * j}];"); scalesAttn.append(r)
        totPrev = rowsPerWg * chunksPerRow
        for i in range((totPrev + threads - 1) // threads):
            c = p.add32(tid, i * threads)
            pv = p.setp("lt.u32", c, totPrev) if totPrev % threads else None
            prevRow = p.shr32(c, cprShift); prevChunk = p.and32(c, chunksPerRow - 1)
            prevRowG = p.add32(blockRow, prevRow)
            prevRowG = p.selp32(p.setp("lt.u32", prevRowG, P["rows"]), prevRowG, rowsMinus1)
            prevDst = p.add32(narrowBase, p.add32(p.mul32(prevRow, narrowStride), p.shl32(prevChunk, 4)))
            prevSrc = p.add64(P["pFfnPrev"], p.widen(p.add32(p.mul32(prevRowG, C), p.shl32(prevChunk, 4))))
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{prevDst}], [{prevSrc}], 16;")
        pacc = [[[None, None] for _ in range(4)] for _ in range(mt)]
        wpCopies = []
        for i in range((w3Chunks + threads - 1) // threads):
            c = p.add32(tid, i * threads)
            pv = p.setp("lt.u32", c, w3Chunks) if w3Chunks % threads else None
            n = p.shr32(c, 1); half = p.and32(c, 1)
            pch = p.xor32(half, p.and32(p.shr32(n, 2), 1))
            dst = p.add32(p.shl32(n, 5), p.shl32(pch, 4))
            src = p.add64(P["pWproj"], p.widen(p.add32(p.shl32(n, 5), p.shl32(half, 4))))
            wpCopies.append((dst, src, pv))
        wpB = [p.add32(p.add32(smem, RING + st * wpStageBytes), p.add32(p.shl32(e, 10), bLaneOff)) for st in range(2)]

        def issue_wproj(stage, step):
            for dst, src, pv in wpCopies:
                saddr = p.add32(p.add32(smem, RING + stage * wpStageBytes), dst)
                gaddr = p.add64(src, p.widen(p.imm32(step * C * 32)))
                pred = f"@{pv} " if pv else ""
                p.emit(f"{pred}{cp_op} [{saddr}], [{gaddr}], 16;")
            issue_a(p.add32(smem, RING + stage * wpStageBytes), C * 32, P["pAtt"], step)
            p.emit("cp.async.commit_group;")

        issue_wproj(0, 0)
        issue_w1(1, 0)
        for step in range(steps):
            stage = step & 1
            p.emit("cp.async.wait_group 0;")
            p.emit("bar.sync 0;")
            if step + 1 < steps: issue_wproj(stage ^ 1, step + 1)
            else: p.emit("cp.async.commit_group;")
            if step == 0:
                for m in range(mt):
                    for h in range(2):
                        for j in range(4):
                            hc = p.reg("b16"); p.emit(f"ld.shared.b16 {hc}, [{stateOut[m]}+{8 * j + 8 * narrowStride * h}];")
                            pacc[m][j][h] = hmul2(p, e4x2_to_f16x2(p, hc), scalesAttn[j])
            a = [ldm4(p, p.add32(p.add32(smem, RING + stage * wpStageBytes + C * 32), aFragOff[m])) for m in range(mt)]
            r0 = ldm4(p, wpB[stage])
            r1 = ldm4(p, p.add32(wpB[stage], 512))
            for m in range(mt):
                mma_e4(p, pacc[m][0], a[m], (r0[0], r0[1]), pacc[m][0])
                mma_e4(p, pacc[m][1], a[m], (r0[2], r0[3]), pacc[m][1])
                mma_e4(p, pacc[m][2], a[m], (r1[0], r1[1]), pacc[m][2])
                mma_e4(p, pacc[m][3], a[m], (r1[2], r1[3]), pacc[m][3])
        for m in range(mt):
            for j in range(4):
                for h in range(2):
                    hc = cvt_e4x2(p, pacc[m][j][h])
                    p.emit(f"st.shared.b16 [{stateOut[m]}+{8 * j + 8 * narrowStride * h}], {hc};")
                    seedRegs.append((m, j, h, hc))
        p.emit("bar.sync 0;")
        if steps > 1: issue_w1(0, 1)
        pStore = p.setp("ne.u32", P["storeState"], 0)
        skipStore = p.label("NOSTATE")
        p.emit(f"@!{pStore} bra.uni {skipStore};")
        store_tile(P["pStateOut"])
        p.emit(f"{skipStore}:")

    # ================= phase 1: hidden = x W1_e (software-pipelined B ldmatrix, 2x weight reuse)
    if not proj:
        issue_w1(0, 0)
    hid = [[zero_tile(p) for _ in range(HIDDEN // 8)] for _ in range(mt)]
    for step in range(steps):
        stage = (step + w1First) & 1
        p.emit("cp.async.wait_group 0;")
        p.emit("bar.sync 0;")
        if step + 1 < steps:
            if not proj or step >= 1: issue_w1(stage ^ 1, step + 1)
        else: issue_w2(stage ^ 1)
        if proj:
            a = [ldm4(p, p.add32(narrowA[m], 32 * step)) for m in range(mt)]
        else:
            a = [ldm4(p, p.add32(stgAddr[stage], p.add32(aFragOff[m], p.imm32(A_OFF)))) for m in range(mt)]
            pSeed = p.setp("eq.u32", e, step)
            for m, j, h, hc in seedRegs:
                p.emit(f"@{pSeed} ld.shared.b16 {hc}, [{p.add32(stgAddr[stage], seedBase[m][h][j >> 1])}+{8 * (j & 1)}];")
        r = ldm4(p, w1B[stage])
        for i2 in range(8):
            if i2 + 1 < 8: rn = ldm4(p, p.add32(w1B[stage], (i2 + 1) * 512))
            for m in range(mt):
                mma_e4(p, hid[m][2 * i2], a[m], (r[0], r[1]), hid[m][2 * i2])
                mma_e4(p, hid[m][2 * i2 + 1], a[m], (r[2], r[3]), hid[m][2 * i2 + 1])
            if i2 + 1 < 8: r = rn

    # ================= phase 2: SiLU, E4, W2_e -> narrow tile
    p.emit("cp.async.wait_group 0;")
    p.emit("bar.sync 0;")
    w2Stage = (steps + w1First) & 1
    k = SiluConsts(p)
    narrow = [[zero_tile(p) for _ in range(4)] for _ in range(mt)]
    for kt in range(4):
        a2_list = []
        for m in range(mt):
            qcodes = []
            for i in range(4):
                s0 = silu(p, hid[m][4 * kt + i][0], k)
                s1 = silu(p, hid[m][4 * kt + i][1], k)
                qcodes.append([b16_to_b32(p, cvt_e4x2(p, s0)), b16_to_b32(p, cvt_e4x2(p, s1))])
            a2_list.append([prmt(p, qcodes[0][0], qcodes[1][0], "0x5410"), prmt(p, qcodes[0][1], qcodes[1][1], "0x5410"),
                            prmt(p, qcodes[2][0], qcodes[3][0], "0x5410"), prmt(p, qcodes[2][1], qcodes[3][1], "0x5410")])
        r0 = ldm4(p, p.add32(w1B[w2Stage], kt * 1024))
        r1 = ldm4(p, p.add32(w1B[w2Stage], kt * 1024 + 512))
        for m in range(mt):
            mma_e4(p, narrow[m][0], a2_list[m], (r0[0], r0[1]), narrow[m][0])
            mma_e4(p, narrow[m][1], a2_list[m], (r0[2], r0[3]), narrow[m][1])
            mma_e4(p, narrow[m][2], a2_list[m], (r1[0], r1[1]), narrow[m][2])
            mma_e4(p, narrow[m][3], a2_list[m], (r1[2], r1[3]), narrow[m][3])

    for m in range(mt):
        for j in range(4):
            for h in range(2):
                hc = cvt_e4x2(p, narrow[m][j][h])
                p.emit(f"st.shared.b16 [{stateOut[m]}+{8 * j + 8 * narrowStride * h}], {hc};")
    p.emit("bar.sync 0;")
    issue_w3(0, 0)

    # ================= phase 3: out = skip * aux + narrow W3[:, 32 e ..]
    acc = [[[None, None] for _ in range(4)] for _ in range(mt)]
    for m, j, h, hc in seedRegs:
        acc[m][j][h] = hmul2(p, e4x2_to_f16x2(p, hc), scales[j])
    for step in range(steps):
        stage = step & 1
        p.emit("cp.async.wait_group 0;")
        p.emit("bar.sync 0;")
        if step + 1 < steps: issue_w3(stage ^ 1, step + 1)
        a = [ldm4(p, p.add32(narrowA[m], 32 * step)) for m in range(mt)]
        r0 = ldm4(p, w3B[stage])
        r1 = ldm4(p, p.add32(w3B[stage], 512))
        for m in range(mt):
            mma_e4(p, acc[m][0], a[m], (r0[0], r0[1]), acc[m][0])
            mma_e4(p, acc[m][1], a[m], (r0[2], r0[3]), acc[m][1])
            mma_e4(p, acc[m][2], a[m], (r1[0], r1[1]), acc[m][2])
            mma_e4(p, acc[m][3], a[m], (r1[2], r1[3]), acc[m][3])

    p.emit("bar.sync 0;")
    for m in range(mt):
        for j in range(4):
            for h in range(2):
                hc = cvt_e4x2(p, acc[m][j][h])
                p.emit(f"st.shared.b16 [{stateOut[m]}+{8 * j + 8 * narrowStride * h}], {hc};")
    p.emit("bar.sync 0;")
    store_tile(P["pOut"])

    skipSig = p.label("SIGDONE")
    p.emit(f"@!{pSignalOn} bra.uni {skipSig};")
    p.emit("fence.acq_rel.gpu;")
    p.emit("bar.sync 0;")
    pT0 = p.setp("eq.u32", tid, 0)
    bIter = p.reg("b32"); p.emit(f"mov.u32 {bIter}, {b0};")
    sigLoop = p.label("SIG")
    p.emit(f"@!{pT0} bra {skipSig};")
    p.emit(f"{sigLoop}:")
    sigAddr = p.add64(P["pSignal"], p.widen(p.shl32(bIter, 2)))
    p.emit(f"red.release.gpu.global.add.u32 [{sigAddr}], 1;")
    p.emit(f"add.u32 {bIter}, {bIter}, 1;")
    p.emit(f"@{p.setp('le.u32', bIter, b1)} bra {sigLoop};")
    p.emit(f"{skipSig}:")
    p.emit("ret;")
    return name, p.finish(), sharedBytes


if __name__ == "__main__":
    C, rowt, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    max_regs = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) else None
    proj = len(sys.argv) > 5 and int(sys.argv[5]) != 0
    mt = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    name, text, shared = generate(C, rowt, max_regs, proj, mt)
    open(out, "w").write(text)
    print(name, shared)
