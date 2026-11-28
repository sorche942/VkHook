"""Exact FP8 two-layer MLP in PTX: D(E4) = E4( E4(SiLU(A * W1)) * W2 ) per batch/expert.

Supports both broadcast input (expert FFN fallback: A[rows][K] broadcast to every expert, H=128, N=32)
and per-branch input (split-512 branch MLP: A[rows][branch*K + 0..K-1], H=256, N=64, broadcast=False).
Uses fused quarter-by-quarter W2 accumulation (low register pressure), cp.async.cg.L2::256B,
and coalesced 16-byte st.global.v4.b32 output via shared memory.

python mlp_e4m3.py <K> out.ptx [stages] [ksub] [mt] [maxregs] [hidden] [nout] [broadcast]
"""
import sys
from ptxgen import Ptx
from swin import *

HIDDEN = 128
NOUT = 32
THREADS = 128
STAGES = 3
KSUB = 1
MT = 1


def generate(K, stages=STAGES, ksub=KSUB, mt=MT, max_regs=None, HIDDEN=HIDDEN, NOUT=NOUT, broadcast=True):
    assert K % (32 * ksub) == 0
    BM = 64 * mt
    steps = K // (32 * ksub)
    stages = min(stages, steps)
    a_bytes = BM * 32 * ksub
    w1_bytes = HIDDEN * 32 * ksub
    stage_bytes = a_bytes + w1_bytes
    w2_bytes = (HIDDEN // 32) * NOUT * 32
    out_bytes = BM * NOUT
    # Alias W2 with W1 ring (staged right after W1 loop, overlapped with SiLU!) -> keeps SMEM <= 24 KB (4 CTAs/SM!).
    shared_bytes = max(stages * stage_bytes, w2_bytes, out_bytes)
    name = (f"mlp_e4m3_K{K}"
            + (f"_M{mt}" if mt != 1 else "")
            + (f"_H{HIDDEN}_N{NOUT}" if (HIDDEN, NOUT) != (128, 32) else "")
            + ("" if broadcast else "_nb"))
    p = Ptx()
    p.lines.append(f"// threads {THREADS}")
    params = [("u64", "pA"), ("u64", "pW1"), ("u64", "pW2"), ("u64", "pD"), ("u32", "rows"), ("u32", "inputStride"),
              ("u32", "inputColumnBase"), ("u32", "outputStride"), ("u32", "outputColumnOffset")]
    p.entry(name, params, shared_bytes, THREADS, max_regs, dynamic_shared=True)
    A = p.load_param_u64("pA"); W1 = p.load_param_u64("pW1"); W2 = p.load_param_u64("pW2"); D = p.load_param_u64("pD")
    rows = p.load_param_u32("rows"); inputStride = p.load_param_u32("inputStride")
    inputColumnBase = p.load_param_u32("inputColumnBase"); outputStride = p.load_param_u32("outputStride")
    outputColumnOffset = p.load_param_u32("outputColumnOffset")
    tid = p.special("tid.x"); expert = p.special("ctaid.x"); rowGroup = p.special("ctaid.y")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    blockRow = p.mul32(rowGroup, BM)
    smem = p.shared_addr(p.imm32(0))
    w2Smem = smem
    rowsMinus1 = p.sub32(rows, 1)
    cp_op = "cp.async.cg.shared.global.L2::256B"
    inColBase = inputColumnBase if broadcast else p.add32(inputColumnBase, p.mul32(expert, p.imm32(K)))
    w1Expert = p.mad_wide(expert, steps * ksub * HIDDEN * 32, W1)

    copies = []
    chunksPerTile = (BM + HIDDEN) * 2
    perTile = chunksPerTile // THREADS
    assert chunksPerTile % THREADS == 0
    for t in range(perTile * ksub):
        cid = p.add32(tid, (t % perTile) * THREADS)
        tileIdx = t // perTile
        isA = p.setp("lt.u32", cid, BM * 2)
        row = p.shr32(cid, 1); chunk = p.and32(cid, 1)
        pchunk = p.xor32(chunk, p.and32(p.shr32(row, 2), 1))
        dstA = p.add32(p.shl32(row, 5), p.add32(p.shl32(pchunk, 4), p.imm32(tileIdx * BM * 32)))
        gRow = p.add32(blockRow, row)
        gRowC = p.selp32(p.setp("lt.u32", gRow, rows), gRow, rowsMinus1)
        aOff = p.add32(p.mul32(gRowC, inputStride), p.add32(inColBase, p.add32(p.shl32(chunk, 4), p.imm32(tileIdx * 32))))
        srcA = p.add64(A, p.widen(aOff))
        cidB = p.sub32(cid, BM * 2)
        n = p.shr32(cidB, 1); chunkB = p.and32(cidB, 1)
        pchunkB = p.xor32(chunkB, p.and32(p.shr32(n, 2), 1))
        dstB = p.add32(a_bytes + tileIdx * HIDDEN * 32, p.add32(p.shl32(n, 5), p.shl32(pchunkB, 4)))
        srcB = p.add64(w1Expert, p.widen(p.add32(p.shl32(n, 5), p.add32(p.shl32(chunkB, 4), p.imm32(tileIdx * HIDDEN * 32)))))
        dst = p.selp32(isA, dstA, dstB)
        src = p.reg("b64"); p.emit(f"selp.b64 {src}, {srcA}, {srcB}, {isA};")
        adv = p.selp32(isA, p.imm32(32 * ksub), p.imm32(HIDDEN * 32 * ksub))
        copies.append((dst, src, adv))

    def issue_stage(slot, stepIdx):
        off = slot * stage_bytes
        for dst, src, adv in copies:
            saddr = p.add32(smem, p.add32(dst, p.imm32(off)))
            gaddr = p.mad_wide(adv, p.imm32(stepIdx), src)
            p.emit(f"{cp_op} [{saddr}], [{gaddr}], 16;")
        p.emit("cp.async.commit_group;")

    def issue_w2():
        w2Expert = p.mad_wide(expert, w2_bytes, W2)
        assert (w2_bytes // 16) % THREADS == 0
        for t in range(w2_bytes // 16 // THREADS):
            cid = p.add32(tid, t * THREADS)
            row = p.shr32(cid, 1); chunk = p.and32(cid, 1)
            pchunk = p.xor32(chunk, p.and32(p.shr32(row, 2), 1))
            dst = p.add32(w2Smem, p.add32(p.shl32(row, 5), p.shl32(pchunk, 4)))
            src = p.add64(w2Expert, p.widen(p.add32(p.shl32(row, 5), p.shl32(chunk, 4))))
            p.emit(f"{cp_op} [{dst}], [{src}], 16;")
        p.emit("cp.async.commit_group;")

    # Prologue stages
    for s in range(max(stages - 1, 1)):
        issue_stage(s, s)

    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPchunkL = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLaneOff = p.add32(p.shl32(p.add32(aRowL, p.mul32(warp, 16 * mt)), 5), p.shl32(aPchunkL, 4))
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPchunkL = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLaneOff = p.add32(p.shl32(bNL, 5), p.shl32(bPchunkL, 4))
    aBaseL = p.add32(smem, aLaneOff)
    bBaseL = p.add32(p.add32(smem, a_bytes), bLaneOff)

    accs = [[zero_tile(p) for _ in range(HIDDEN // 8)] for _ in range(mt)]

    # Fully unrolled K loop (K is 64/128/256 -> 2/4/8 steps!)
    for step in range(steps):
        slot = step % stages
        p.emit(f"cp.async.wait_group {max(stages - 2, 0)};")
        p.emit("bar.sync 0;")
        if stages > 1:
            j = step + stages - 1
            if j < steps: issue_stage(j % stages, j)
            else: p.emit("cp.async.commit_group;")
        off = slot * stage_bytes
        for kt in range(ksub):
            aRegs = [ldm4(p, f"{aBaseL}+{off + kt * BM * 32 + i * 512}") for i in range(mt)]
            r = ldm4(p, f"{bBaseL}+{off + kt * HIDDEN * 32}")
            for q in range(HIDDEN // 16):
                if q + 1 < HIDDEN // 16:
                    rn = ldm4(p, f"{bBaseL}+{off + kt * HIDDEN * 32 + (q + 1) * 512}")
                for i in range(mt):
                    mma_e4(p, accs[i][2 * q], aRegs[i], (r[0], r[1]), accs[i][2 * q])
                    mma_e4(p, accs[i][2 * q + 1], aRegs[i], (r[2], r[3]), accs[i][2 * q + 1])
                if q + 1 < HIDDEN // 16:
                    r = rn

    # Stage W2 into smem[0..w2_bytes) overlapped with SiLU!
    p.emit("bar.sync 0;")
    issue_w2()

    siluK = SiluConsts(p)
    zero = imm(p, 0)
    for i in range(mt):
        for u in range(HIDDEN // 8):
            accs[i][u] = [nanzero(p, silu(p, accs[i][u][0], siluK), zero),
                          nanzero(p, silu(p, accs[i][u][1], siluK), zero)]
    p.emit("cp.async.wait_group 0;")
    p.emit("bar.sync 0;")

    # Quarter-by-quarter E4 pack + W2 MMA
    acc2s = [[zero_tile(p) for _ in range(NOUT // 8)] for _ in range(mt)]
    w2LaneBase = p.add32(w2Smem, bLaneOff)
    for kt in range(HIDDEN // 32):
        af_list = []
        for i in range(mt):
            qcodes = [[b16_to_b32(p, cvt_e4x2(p, accs[i][4 * kt + u][0])),
                       b16_to_b32(p, cvt_e4x2(p, accs[i][4 * kt + u][1]))] for u in range(4)]
            af_list.append([
                prmt(p, qcodes[0][0], qcodes[1][0], "0x5410"),
                prmt(p, qcodes[0][1], qcodes[1][1], "0x5410"),
                prmt(p, qcodes[2][0], qcodes[3][0], "0x5410"),
                prmt(p, qcodes[2][1], qcodes[3][1], "0x5410"),
            ])
        for q in range(NOUT // 16):
            r = ldm4(p, f"{w2LaneBase}+{kt * NOUT * 32 + q * 512}")
            for i in range(mt):
                mma_e4(p, acc2s[i][2 * q], af_list[i], (r[0], r[1]), acc2s[i][2 * q])
                mma_e4(p, acc2s[i][2 * q + 1], af_list[i], (r[2], r[3]), acc2s[i][2 * q + 1])

    # Coalesced 16-byte global stores via smem[0..BM*NOUT)
    p.emit("bar.sync 0;")
    g = p.shr32(lane, 2); t = p.and32(lane, 3)
    rowShift = NOUT.bit_length() - 1
    chunksPerRow = NOUT // 16
    cprShift = chunksPerRow.bit_length() - 1
    for i in range(mt):
        for h in range(2):
            rowL = p.add32(p.mul32(warp, 16 * mt), p.add32(g, p.imm32(16 * i + 8 * h)))
            rowOff = p.add32(smem, p.add32(p.shl32(rowL, rowShift), p.shl32(t, 1)))
            for j in range(NOUT // 8):
                hc = cvt_e4x2(p, nanzero(p, acc2s[i][j][h], zero))
                p.emit(f"st.shared.b16 [{rowOff}+{8 * j}], {hc};")
    p.emit("bar.sync 0;")

    outColBase = p.add32(outputColumnOffset, p.mul32(expert, NOUT))
    totChunks = BM * chunksPerRow
    for i in range((totChunks + THREADS - 1) // THREADS):
        c = p.add32(tid, i * THREADS)
        pv = p.setp("lt.u32", c, totChunks) if totChunks % THREADS else None
        row = p.shr32(c, cprShift); ch = p.and32(c, chunksPerRow - 1)
        gRow = p.add32(blockRow, row)
        ok = p.setp("lt.u32", gRow, rows)
        if pv is not None: p.emit(f"and.pred {ok}, {ok}, {pv};")
        r = p.regs("b32", 4)
        p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{p.add32(smem, p.add32(p.shl32(row, rowShift), p.shl32(ch, 4)))}];")
        gOff = p.add32(p.mul32(gRow, outputStride), p.add32(outColBase, p.shl32(ch, 4)))
        p.emit(f"@{ok} st.global.v4.b32 [{p.add64(D, p.widen(gOff))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
    p.emit("ret;")
    return name, p.finish(), shared_bytes


if __name__ == "__main__":
    K, out = int(sys.argv[1]), sys.argv[2]
    stages = int(sys.argv[3]) if len(sys.argv) > 3 else STAGES
    ksub = int(sys.argv[4]) if len(sys.argv) > 4 else KSUB
    mt = int(sys.argv[5]) if len(sys.argv) > 5 else MT
    max_regs = int(sys.argv[6]) if len(sys.argv) > 6 and int(sys.argv[6]) else None
    hidden = int(sys.argv[7]) if len(sys.argv) > 7 else HIDDEN
    nout = int(sys.argv[8]) if len(sys.argv) > 8 else NOUT
    broadcast = not (len(sys.argv) > 9 and int(sys.argv[9]) == 0)
    name, text, shared = generate(K, stages, ksub, mt, max_regs, hidden, nout, broadcast)
    with open(out, "w", newline="\n") as f:
        f.write(text)
    print(name, shared)
