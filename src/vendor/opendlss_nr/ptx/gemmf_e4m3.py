"""High-throughput FP8->FP16 GEMM in PTX (32 KB SMEM = 3 CTAs/SM on Blackwell SM120, portable to Ada SM89).

Eliminates split-K VRAM traffic and atomic reductions via exact in-CTA partition accumulation (partSteps),
keeps shared memory <= 32 KB (no separate residual tile in SMEM; sequential F16/E4 staging for dual outputs),
uses cp.async.cg.shared.global.L2::256B + software-pipelined ldmatrix.

D = A[rows][K] x W (E4, k32-tile-major [K/32][Nmatrix][32]), with exact bit-identical arithmetic:
- RES (1): partition 0 starts seeded from round_f16(E4 residual * f16 scale); partitions 1.. start from 0.
- Partitions (partSteps > 0): every partSteps k32 steps, total = (first ? acc : hadd2(total, acc)); acc = 0.
- SILU (2): exact cubic SiLU on f16 result.
- E4 (4): E4M3 output; F16 (8): f16 output (both: dual).
- Single-counter chaining (pWait / waitExpected / pSignal).

python gemmf_e4m3.py <K> <flags> <partSteps> <BM> out.ptx [stages] [warpsM] [warpsN]
"""
import sys
from ptxgen import Ptx
from swin import *

F_RES, F_SILU, F_E4, F_F16 = 1, 2, 4, 8
BN = 128


def generate(K, flags, part_steps, BM, stages=4, warps_m=None, warps_n=2):
    assert K % 32 == 0
    steps = K // 32
    assert steps >= 2
    assert part_steps == 0 or (part_steps > 0 and steps % part_steps == 0)
    use_part = part_steps > 0 and part_steps < steps
    if warps_m is None:
        # 4 warps (2x2) when unpartitioned (MT=4 for BM=128 -> 4x B reuse, 329 TFLOPS) or BM=64 (MT=2).
        # 8 warps (4x2) when partitioned at BM=128 (MT=2 -> acc+total fits in 64 regs/thread, 345 TFLOPS!).
        warps_m = 4 if (BM == 128 and use_part) else 2
    assert BM % (16 * warps_m) == 0 and BN % (16 * warps_n) == 0
    WM = BM // warps_m
    WN = BN // warps_n
    MT = WM // 16
    NT = WN // 8
    assert NT % 2 == 0
    warps = warps_m * warps_n
    threads = 32 * warps
    stages = min(stages, steps)
    assert stages >= 2

    A_BYTES = BM * 32
    B_BYTES = BN * 32
    STAGE_BYTES = A_BYTES + B_BYTES
    ring_bytes = stages * STAGE_BYTES
    res, siluF, outE4, outF16 = bool(flags & F_RES), bool(flags & F_SILU), bool(flags & F_E4), bool(flags & F_F16)
    assert outE4 or outF16
    # Sequential epilogue staging: dual output reuses smem[0..] for F16 then E4 -> stays <= 32 KB!
    epilogue_bytes = max(BM * 256 if outF16 else 0, BM * 128 if outE4 else 0)
    shared_bytes = max(ring_bytes, epilogue_bytes)

    name = f"gemmf_e4m3_K{K}_f{flags}_p{part_steps}_m{BM}"
    p = Ptx()
    p.lines.append(f"// threads {threads}")
    params = [("u64", "pA"), ("u64", "pW"), ("u64", "pRes"), ("u64", "pAux"), ("u64", "pOut"), ("u64", "pOut16"),
              ("u32", "rows"), ("u32", "inputStride"), ("u32", "inputColumnBase"), ("u32", "Nmatrix"),
              ("u32", "weightColumnOffset"), ("u32", "outputStride"), ("u32", "outputColumnOffset"), ("u32", "auxHalfOffset"),
              ("u64", "pWait"), ("u32", "waitExpected"), ("u64", "pSignal"), ("u64", "pError")]
    p.entry(name, params, shared_bytes, threads, None, dynamic_shared=True)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}

    tid = p.special("tid.x"); colGroup = p.special("ctaid.x"); rowGroup = p.special("ctaid.y")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    warpM = p.and32(warp, warps_m - 1)
    warpN = p.shr32(warp, warps_m.bit_length() - 1)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    zero32 = p.imm32(0)

    pWaitOn = p.setp("ne.u64", P["pWait"], "0")
    sync_wait(p, P["pWait"], zero32, zero32, P["waitExpected"], lane, pWaitOn, warp, error64=P["pError"])

    blockRow = p.mul32(rowGroup, p.imm32(BM))
    colBase = p.shl32(colGroup, p.imm32(7))
    warpCol = p.add32(colBase, p.mul32(warpN, p.imm32(WN)))
    rowsMinus1 = p.sub32(P["rows"], p.imm32(1))
    wStep = p.shl32(P["Nmatrix"], p.imm32(5))
    wStep64 = p.widen(wStep)

    # ---- cp.async descriptors for A (BM*2 chunks) and B (BN*2 = 256 chunks)
    a_chunks = BM * 2
    a_copies = []
    for i in range((a_chunks + threads - 1) // threads):
        c = p.add32(tid, i * threads)
        pv = p.setp("lt.u32", c, a_chunks) if a_chunks % threads else None
        row = p.shr32(c, 1); chunk = p.and32(c, 1)
        pch = p.xor32(chunk, p.and32(p.shr32(row, 2), 1))
        dst = p.add32(smem, p.add32(p.shl32(row, 5), p.shl32(pch, 4)))
        gRow = p.add32(blockRow, row)
        gRowC = p.selp32(p.setp("lt.u32", gRow, P["rows"]), gRow, rowsMinus1)
        src = p.add64(P["pA"], p.widen(p.add32(p.mul32(gRowC, P["inputStride"]),
                                               p.add32(P["inputColumnBase"], p.shl32(chunk, 4)))))
        a_copies.append((dst, src, pv))

    b_chunks = BN * 2
    b_copies = []
    for i in range((b_chunks + threads - 1) // threads):
        c = p.add32(tid, i * threads)
        pv = p.setp("lt.u32", c, b_chunks) if b_chunks % threads else None
        n = p.shr32(c, 1); chunk = p.and32(c, 1)
        pch = p.xor32(chunk, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(smem, p.add32(p.imm32(A_BYTES), p.add32(p.shl32(n, 5), p.shl32(pch, 4))))
        wRow = p.add32(P["weightColumnOffset"], p.add32(colBase, n))
        src = p.add64(P["pW"], p.widen(p.add32(p.shl32(wRow, 5), p.shl32(chunk, 4))))
        r = p.reg("b64"); p.emit(f"mov.b64 {r}, {src};")
        b_copies.append((dst, r, pv))

    cp_op = "cp.async.cg.shared.global.L2::256B"

    def issue_stage(slot, stepIdx):
        off = slot * STAGE_BYTES
        for dst, src, pv in a_copies:
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{dst}+{off}], [{src}+{32 * stepIdx}], 16;")
        for dst, ptr, pv in b_copies:
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{dst}+{off}], [{ptr}], 16;")
            p.emit(f"add.u64 {ptr}, {ptr}, {wStep64};")
        p.emit("cp.async.commit_group;")

    # ---- Prologue: start async copies immediately so residual loads overlap with stage 0 latency
    for s in range(stages - 1):
        issue_stage(s, s)

    # ---- ldmatrix lane addresses
    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPchL = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLane = p.add32(smem, p.add32(p.shl32(p.add32(aRowL, p.mul32(warpM, p.imm32(WM))), 5), p.shl32(aPchL, 4)))

    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPchL = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLane = p.add32(smem, p.add32(p.imm32(A_BYTES), p.add32(p.shl32(p.add32(bNL, p.mul32(warpN, p.imm32(WN))), 5), p.shl32(bPchL, 4))))

    # ---- Residual seeding directly from L1-cached global memory (zero SMEM overhead!)
    if res:
        auxAddr = p.add64(P["pAux"], p.widen(p.shl32(p.add32(P["auxHalfOffset"], p.add32(warpCol, p.shl32(t, 1))), 1)))
        scales = []
        for j in range(NT):
            r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{auxAddr}+{16 * j}];"); scales.append(r)
        resCol = p.add32(P["outputColumnOffset"], p.add32(warpCol, p.shl32(t, 1)))
        resCodes = {}
        for m in range(MT):
            for h in range(2):
                gRow = p.add32(blockRow, p.add32(p.mul32(warpM, p.imm32(WM)), p.add32(g, p.imm32(16 * m + 8 * h))))
                ok = p.setp("lt.u32", gRow, P["rows"])
                rowAddr = p.add64(P["pRes"], p.widen(p.add32(p.mul32(gRow, P["outputStride"]), resCol)))
                for j in range(NT):
                    hc = p.reg("b16"); p.emit(f"mov.b16 {hc}, 0;")
                    p.emit(f"@{ok} ld.global.nc.b16 {hc}, [{rowAddr}+{8 * j}];")
                    resCodes[m, j, h] = hc
        acc = [[[hmul2(p, e4x2_to_f16x2(p, resCodes[m, j, h]), scales[j]) for h in range(2)] for j in range(NT)] for m in range(MT)]
    else:
        acc = [[zero_tile(p) for _ in range(NT)] for _ in range(MT)]

    total = [[zero_tile(p) for _ in range(NT)] for _ in range(MT)] if use_part else None

    # ---- Main K loop with software-pipelined ldmatrix
    for step in range(steps):
        slot = step % stages
        p.emit(f"cp.async.wait_group {stages - 2};")
        p.emit("bar.sync 0;")
        j = step + stages - 1
        if j < steps:
            issue_stage(j % stages, j)
        else:
            p.emit("cp.async.commit_group;")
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
        if use_part and ((step + 1) % part_steps == 0):
            firstP = (step + 1) == part_steps
            moreP = (step + 1) < steps
            for m in range(MT):
                for n in range(NT):
                    for h in range(2):
                        if firstP:
                            p.emit(f"mov.b32 {total[m][n][h]}, {acc[m][n][h]};")
                        else:
                            s2 = hadd2(p, total[m][n][h], acc[m][n][h])
                            p.emit(f"mov.b32 {total[m][n][h]}, {s2};")
                        if moreP:
                            p.emit(f"mov.b32 {acc[m][n][h]}, 0;")

    if use_part:
        acc = total

    p.emit("bar.sync 0;")
    if siluF:
        k = SiluConsts(p)
        for m in range(MT):
            for j in range(NT):
                for h in range(2):
                    acc[m][j][h] = silu(p, acc[m][j][h], k)

    # ---- Epilogue: F16 (if requested), then E4 (if requested), aliasing smem[0..] sequentially
    if outF16:
        # f16 tile [BM][256 B], 16-byte chunk ^= row & 7 (conflict-free C stores & v4 loads)
        for m in range(MT):
            for h in range(2):
                rowL = p.add32(p.mul32(warpM, p.imm32(WM)), p.add32(g, p.imm32(16 * m + 8 * h)))
                rowOff = p.add32(smem, p.add32(p.shl32(rowL, 8), p.shl32(t, 2)))
                for j in range(NT):
                    colChunk = p.add32(p.mul32(warpN, p.imm32(NT)), p.imm32(j))
                    chunk = p.shl32(p.xor32(colChunk, g), 4)
                    p.emit(f"st.shared.b32 [{p.add32(rowOff, chunk)}], {acc[m][j][h]};")
        p.emit("bar.sync 0;")
        f16Chunks = BM * 16
        for i in range((f16Chunks + threads - 1) // threads):
            c = p.add32(tid, p.imm32(threads * i))
            pv = p.setp("lt.u32", c, f16Chunks) if f16Chunks % threads else None
            row = p.shr32(c, 4); chunk = p.and32(c, 15)
            phys = p.add32(smem, p.add32(p.shl32(row, 8), p.shl32(p.xor32(chunk, p.and32(row, 7)), 4)))
            r = p.regs("b32", 4)
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{phys}];")
            gRowO = p.add32(blockRow, row)
            ok = p.setp("lt.u32", gRowO, P["rows"])
            if pv is not None: p.emit(f"and.pred {ok}, {ok}, {pv};")
            off = p.add32(p.mul32(gRowO, P["outputStride"]), p.add32(P["outputColumnOffset"], p.add32(colBase, p.shl32(chunk, 3))))
            p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pOut16'], p.widen(p.shl32(off, 1)))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
        if outE4:
            p.emit("bar.sync 0;")

    if outE4:
        # E4 tile [BM][128 B], 16-byte chunk ^= row & 7
        for m in range(MT):
            for h in range(2):
                rowL = p.add32(p.mul32(warpM, p.imm32(WM)), p.add32(g, p.imm32(16 * m + 8 * h)))
                rowOff = p.add32(smem, p.add32(p.shl32(rowL, 7), p.shl32(t, 1)))
                for j in range(NT):
                    colChunk = p.add32(p.mul32(warpN, p.imm32(NT // 2)), p.imm32(j >> 1))
                    chunk = p.add32(p.shl32(p.xor32(colChunk, g), 4), p.imm32(8 * (j & 1)))
                    hc = cvt_e4x2(p, acc[m][j][h])
                    p.emit(f"st.shared.b16 [{p.add32(rowOff, chunk)}], {hc};")
        p.emit("bar.sync 0;")
        e4Chunks = BM * 8
        for i in range((e4Chunks + threads - 1) // threads):
            c = p.add32(tid, p.imm32(threads * i))
            pv = p.setp("lt.u32", c, e4Chunks) if e4Chunks % threads else None
            row = p.shr32(c, 3); chunk = p.and32(c, 7)
            phys = p.add32(smem, p.add32(p.shl32(row, 7), p.shl32(p.xor32(chunk, p.and32(row, 7)), 4)))
            r = p.regs("b32", 4)
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{phys}];")
            gRowO = p.add32(blockRow, row)
            ok = p.setp("lt.u32", gRowO, P["rows"])
            if pv is not None: p.emit(f"and.pred {ok}, {ok}, {pv};")
            off = p.add32(p.mul32(gRowO, P["outputStride"]), p.add32(P["outputColumnOffset"], p.add32(colBase, p.shl32(chunk, 4))))
            p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pOut'], p.widen(off))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    pSignalOn = p.setp("ne.u64", P["pSignal"], "0")
    sync_signal(p, [P["pSignal"]], tid, pSignalOn)
    p.emit("ret;")
    return name, p.finish(), shared_bytes


if __name__ == "__main__":
    K, flags, part_steps, BM, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    stages = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    wm = int(sys.argv[7]) if len(sys.argv) > 7 and int(sys.argv[7]) else None
    wn = int(sys.argv[8]) if len(sys.argv) > 8 else 2
    name, text, shared = generate(K, flags, part_steps, BM, stages, wm, wn)
    open(out, "w").write(text)
    print(name, shared)
