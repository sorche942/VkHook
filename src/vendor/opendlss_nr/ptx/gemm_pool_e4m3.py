"""Fused FP8 GEMM + residual + E4 output + 2x2 box-pool E4 downsample in one PTX kernel.

Replaces BOTH the encoder-stage final projection GEMM (f13: F16 raw + E4 dual) AND downsample2x:
- Eliminates 251 MB of F16 DRAM write+read traffic, 4 kernel launches, and ~67 MB of F16 VRAM at 4K!
- Each CTA computes an 8x8 spatial tile (64 pixels) x BN columns (BN=64 for K=64; BN=128 for K=128/256/512).
- Within each 16x8 MMA accumulator tile, lane (g even) holds pixel (2*qx, 2*qy) in h=0 and (2*qx, 2*qy+1) in h=1,
  while lane (g+1 = lane ^ 4) holds (2*qx+1, 2*qy) and (2*qx+1, 2*qy+1): the entire 2x2 FP16 box pool
  ((a+b)+(c+d))*0.25 runs in registers with zero F16 shared memory and zero F16 global traffic!
- Supports window-row counter chaining (pWaitRows) with zero div.u32 (3D grid (N/BN, tilesX, tilesY)).

python gemm_pool_e4m3.py <K> <BN> out.ptx [stages]
"""
import sys
from ptxgen import Ptx
from swin import *

BM = 64   # 8x8 spatial pixels per CTA


def generate(K, BN=128, stagesWanted=3):
    assert K % 32 == 0 and BN in (64, 128)
    steps = K // 32
    stages = min(stagesWanted, steps)
    assert stages >= 2
    warps_m = 2
    warps_n = 1 if BN == 64 else 2
    warps = warps_m * warps_n
    threads = 32 * warps
    WM = BM // warps_m   # 32 rows/warp -> MT = 2
    WN = BN // warps_n   # 64 cols/warp -> NT = 8
    MT = WM // 16        # 2
    NT = WN // 8         # 8
    STAGE_BYTES = (BM + BN) * 32
    ring_bytes = stages * STAGE_BYTES
    shared_bytes = max(ring_bytes, BM * BN)

    name = f"gemm_pool_e4m3_K{K}_n{BN}"
    p = Ptx()
    p.lines.append(f"// threads {threads}")
    params = [("u64", "pA"), ("u64", "pW"), ("u64", "pRes"), ("u64", "pAux"), ("u64", "pOut"), ("u64", "pPooled"),
              ("u32", "inWidth"), ("u32", "inHeight"), ("u32", "outWidth"), ("u32", "outHeight"),
              ("u32", "Nmatrix"), ("u32", "auxHalfOffset"),
              ("u64", "pWaitRows"), ("u32", "waitExpected"), ("u32", "waitShiftY"), ("u64", "pError")]
    p.entry(name, params, shared_bytes, threads, None, dynamic_shared=True)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}

    tid = p.special("tid.x"); colGroup = p.special("ctaid.x"); tileX = p.special("ctaid.y"); tileY = p.special("ctaid.z")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    warpM = p.and32(warp, warps_m - 1)
    warpN = p.shr32(warp, 1) if warps_n > 1 else p.imm32(0)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    zero = imm(p, 0)
    cp_op = "cp.async.cg.shared.global.L2::256B"

    baseX = p.shl32(tileX, 3)
    baseY = p.shl32(tileY, 3)
    colBase = p.shl32(colGroup, BN.bit_length() - 1)
    warpCol = p.add32(colBase, p.shl32(warpN, 6)) if warps_n > 1 else colBase

    # ---- optional window-row chaining wait (zero div.u32!)
    pWaitOn = p.setp("ne.u64", P["pWaitRows"], 0)
    yLast = p.add32(baseY, 7)
    hm1 = p.sub32(P["inHeight"], 1)
    yLast = p.selp32(p.setp("gt.u32", yLast, hm1), hm1, yLast)
    wy0 = p.shr32(p.add32(baseY, P["waitShiftY"]), 3)
    wy1 = p.shr32(p.add32(yLast, P["waitShiftY"]), 3)
    sync_wait(p, P["pWaitRows"], wy0, wy1, P["waitExpected"], lane, pWaitOn, warp, error64=P["pError"])

    # ---- A cp.async descriptors: 128 chunks (64 pixels x 2 chunks of 16B)
    aCopies = []
    for i in range(BM * 2 // threads):
        c = p.add32(tid, i * threads)
        row = p.shr32(c, 1); chunk = p.and32(c, 1)
        pch = p.xor32(chunk, p.and32(p.shr32(row, 2), 1))
        dst = p.add32(smem, p.add32(p.shl32(row, 5), p.shl32(pch, 4)))
        px = p.add32(baseX, p.and32(row, 7)); py = p.add32(baseY, p.shr32(row, 3))
        okX = p.setp("lt.u32", px, P["inWidth"]); okY = p.setp("lt.u32", py, P["inHeight"])
        ok = p.reg("pred"); p.emit(f"and.pred {ok}, {okX}, {okY};")
        gRow = p.selp32(ok, p.mad32(py, P["inWidth"], px), p.imm32(0))
        src = p.add64(P["pA"], p.widen(p.add32(p.mul32(gRow, p.imm32(K)), p.shl32(chunk, 4))))
        aCopies.append((dst, src))

    # ---- B cp.async descriptors: BN * 2 chunks
    wStep64 = p.widen(p.shl32(P["Nmatrix"], 5))
    bCopies = []
    for i in range(BN * 2 // threads):
        c = p.add32(tid, i * threads)
        n = p.shr32(c, 1); chunk = p.and32(c, 1)
        pch = p.xor32(chunk, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(smem, p.add32(p.imm32(BM * 32), p.add32(p.shl32(n, 5), p.shl32(pch, 4))))
        wRow = p.add32(colBase, n)
        src = p.add64(P["pW"], p.widen(p.add32(p.shl32(wRow, 5), p.shl32(chunk, 4))))
        r = p.reg("b64"); p.emit(f"mov.b64 {r}, {src};")
        bCopies.append((dst, r))

    def issue_stage(slot, stepIdx):
        off = slot * STAGE_BYTES
        for dst, src in aCopies:
            p.emit(f"{cp_op} [{dst}+{off}], [{src}+{32 * stepIdx}], 16;")
        for dst, ptr in bCopies:
            p.emit(f"{cp_op} [{dst}+{off}], [{ptr}], 16;")
            p.emit(f"add.u64 {ptr}, {ptr}, {wStep64};")
        p.emit("cp.async.commit_group;")

    for s in range(stages - 1):
        issue_stage(s, s)

    # ---- ldmatrix addresses
    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPch = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLane = p.add32(smem, p.add32(p.shl32(p.add32(aRowL, p.shl32(warpM, 5)), 5), p.shl32(aPch, 4)))
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPch = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLane = p.add32(smem, p.add32(p.imm32(BM * 32), p.add32(p.shl32(p.add32(bNL, p.shl32(warpN, 6)) if warps_n > 1 else bNL, 5), p.shl32(bPch, 4))))

    # ---- Residual seeding directly from L1-cached global memory (overlapped with prologue cp.async)
    auxAddr = p.add64(P["pAux"], p.widen(p.shl32(p.add32(P["auxHalfOffset"], p.add32(warpCol, p.shl32(t, 1))), 1)))
    scales = []
    for j in range(NT):
        r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{auxAddr}+{16 * j}];"); scales.append(r)
    resCol = p.add32(warpCol, p.shl32(t, 1))
    resCodes = {}
    for m in range(MT):
        for h in range(2):
            rowL = p.add32(p.shl32(warpM, 5), p.add32(g, p.imm32(16 * m + 8 * h)))
            px = p.add32(baseX, p.and32(rowL, 7)); py = p.add32(baseY, p.shr32(rowL, 3))
            okX = p.setp("lt.u32", px, P["inWidth"]); okY = p.setp("lt.u32", py, P["inHeight"])
            ok = p.reg("pred"); p.emit(f"and.pred {ok}, {okX}, {okY};")
            gRow = p.mad32(py, P["inWidth"], px)
            rowAddr = p.add64(P["pRes"], p.widen(p.add32(p.mul32(gRow, P["Nmatrix"]), resCol)))
            for j in range(NT):
                hc = p.reg("b16"); p.emit(f"mov.b16 {hc}, 0;")
                p.emit(f"@{ok} ld.global.nc.b16 {hc}, [{rowAddr}+{8 * j}];")
                resCodes[m, j, h] = hc
    acc = [[[hmul2(p, e4x2_to_f16x2(p, resCodes[m, j, h]), scales[j]) for h in range(2)] for j in range(NT)] for m in range(MT)]

    # ---- Main K loop with pipelined B ldmatrix
    for step in range(steps):
        slot = step % stages
        p.emit(f"cp.async.wait_group {stages - 2};")
        p.emit("bar.sync 0;")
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

    # ---- Epilogue 1: full-res E4 skip output via smem[0..64*BN)
    p.emit("bar.sync 0;")
    rowShift = BN.bit_length() - 1
    chunksPerRow = BN // 16
    cprShift = chunksPerRow.bit_length() - 1
    for m in range(MT):
        for h in range(2):
            rowL = p.add32(p.shl32(warpM, 5), p.add32(g, p.imm32(16 * m + 8 * h)))
            rowOff = p.add32(smem, p.add32(p.shl32(rowL, rowShift), p.add32(p.shl32(warpN, 6) if warps_n > 1 else p.imm32(0), p.shl32(t, 1))))
            for j in range(NT):
                hc = cvt_e4x2(p, nanzero(p, acc[m][j][h], zero))
                p.emit(f"st.shared.b16 [{rowOff}+{8 * j}], {hc};")
    p.emit("bar.sync 0;")

    totE4 = BM * chunksPerRow
    for i in range(totE4 // threads):
        c = p.add32(tid, i * threads)
        row = p.shr32(c, cprShift); ch = p.and32(c, chunksPerRow - 1)
        px = p.add32(baseX, p.and32(row, 7)); py = p.add32(baseY, p.shr32(row, 3))
        okX = p.setp("lt.u32", px, P["inWidth"]); okY = p.setp("lt.u32", py, P["inHeight"])
        ok = p.reg("pred"); p.emit(f"and.pred {ok}, {okX}, {okY};")
        r = p.regs("b32", 4)
        p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{p.add32(smem, p.add32(p.shl32(row, rowShift), p.shl32(ch, 4)))}];")
        gOff = p.add32(p.mul32(p.mad32(py, P["inWidth"], px), P["Nmatrix"]), p.add32(colBase, p.shl32(ch, 4)))
        p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pOut'], p.widen(gOff))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    # ---- Epilogue 2: in-register 2x2 FP16 box pool -> E4 pooled output via smem[0..16*BN)!
    p.emit("bar.sync 0;")
    quarter = imm(p, "0x34003400")
    gEven = p.setp("eq.u32", p.and32(g, 1), 0)
    qx = p.shr32(g, 1)   # 0..3 within tile
    sx1 = p.add32(baseX, p.add32(g, 1))
    inX = p.setp("lt.u32", sx1, P["inWidth"])
    for m in range(MT):
        qy = p.add32(p.shl32(warpM, 1), p.imm32(m))    # 0..3 within tile
        sy1 = p.add32(baseY, p.add32(p.shl32(qy, 1), 1))
        inY = p.setp("lt.u32", sy1, P["inHeight"])
        inPool = p.reg("pred"); p.emit(f"and.pred {inPool}, {inX}, {inY};")
        poolRow = p.add32(p.shl32(qy, 2), qx)          # 0..15
        rowOff = p.add32(smem, p.add32(p.shl32(poolRow, rowShift), p.add32(p.shl32(warpN, 6) if warps_n > 1 else p.imm32(0), p.shl32(t, 1))))
        for j in range(NT):
            a, c = acc[m][j][0], acc[m][j][1]
            b = shfl_xor(p, a, 4); d = shfl_xor(p, c, 4)
            v = hmul2(p, hadd2(p, hadd2(p, a, b), hadd2(p, c, d)), quarter)
            v = p.selp32(inPool, v, zero)
            hc = cvt_e4x2(p, nanzero(p, v, zero))
            p.emit(f"@{gEven} st.shared.b16 [{rowOff}+{8 * j}], {hc};")
    p.emit("bar.sync 0;")

    totPool = 16 * chunksPerRow   # 64 chunks for BN=64 (1/thread), 128 chunks for BN=128 (1/thread)
    assert totPool == threads
    poolRow = p.shr32(tid, cprShift); ch = p.and32(tid, chunksPerRow - 1)
    ox = p.add32(p.shl32(tileX, 2), p.and32(poolRow, 3))
    oy = p.add32(p.shl32(tileY, 2), p.shr32(poolRow, 2))
    okX = p.setp("lt.u32", ox, P["outWidth"]); okY = p.setp("lt.u32", oy, P["outHeight"])
    ok = p.reg("pred"); p.emit(f"and.pred {ok}, {okX}, {okY};")
    r = p.regs("b32", 4)
    p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{p.add32(smem, p.add32(p.shl32(poolRow, rowShift), p.shl32(ch, 4)))}];")
    gOff = p.add32(p.mul32(p.mad32(oy, P["outWidth"], ox), P["Nmatrix"]), p.add32(colBase, p.shl32(ch, 4)))
    p.emit(f"@{ok} st.global.v4.b32 [{p.add64(P['pPooled'], p.widen(gOff))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
    p.emit("ret;")
    return name, p.finish(), shared_bytes


if __name__ == "__main__":
    K, BN, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    stages = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    name, text, shared = generate(K, BN, stages)
    with open(out, "w", newline="\n") as f:
        f.write(text)
    print(name, shared)
