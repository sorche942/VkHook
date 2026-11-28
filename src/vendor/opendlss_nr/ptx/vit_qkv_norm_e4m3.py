"""Fused ViT QKV projection + cosine normalization + V^T key-permuted transpose in one PTX kernel.

Replaces BOTH the ViT QKV GEMM (tokens x 1024 -> 3072 f16, partition 512) AND global_normalize_e4m3:
- Eliminates writing/reading 100+ MB of FP16 QKV to DRAM per frame.
- Eliminates split-K partials/atomics via exact in-CTA partition accumulation (partSteps = 16 = 512).
- BM=128 (MT=2, 4 warps, 28 KB SMEM = 3 CTAs/SM): 2x B weight reuse, 2x fewer B ldmatrix, and all 128
  threads normalize Q/K and transpose V^T in parallel with coalesced 16-byte st.global.v4.b32 stores.

Grid: (heads = 32, ceil(padded / 128)), 128 threads (4 warps).
Each workgroup computes 128 tokens x 96 columns (1 head: 32 Q + 32 K + 32 V) and writes the per-head E4 planes:
  Q   [head][padded][32 B]                        at 0
  K   [head][padded][32 B]                        at heads * padded * 32
  V^T [head][32 dims][padded] (key_position)      at 2 * heads * padded * 32
Arithmetic is 100% bit-identical to gemmv_e4m3 (partition 512) + global_normalize_e4m3.

python vit_qkv_norm_e4m3.py <K> <partSteps> out.ptx [stages]
"""
import sys
from ptxgen import Ptx
from swin import *

THREADS = 128
BM = 128
MT = 2
BN = 96       # 1 head = 32 Q + 32 K + 32 V
A_BYTES = BM * 32   # 4096 B per k32 step
B_BYTES = BN * 32   # 3072 B per k32 step
STAGE_BYTES = A_BYTES + B_BYTES   # 7168 B per k32 step


def key_position(p, token):
    """Physical key position within the V^T row (matches global_attention_stream_e4m3.py)."""
    return p.or32(
        p.or32(p.and32(token, p.imm32(0xffffffe0 | 16)), p.shl32(p.shr32(p.and32(token, 7), 1), 2)),
        p.or32(p.and32(token, 1), p.shl32(p.shr32(p.and32(token, 15), 3), 1)),
    )


def generate(K=1024, part_steps=16, stages=4):
    assert K % 32 == 0
    steps = K // 32
    assert part_steps > 0 and steps % part_steps == 0
    stages = min(stages, steps)
    assert stages >= 2
    ring_bytes = stages * STAGE_BYTES   # 28672 B (<= 32 KB -> 3 CTAs/SM!)
    # Epilogue smem: 128 tokens x 96 f16, padded stride 104 f16 (208 B) -> 26624 B <= 28672 B.
    F16_STRIDE = 208
    epilogue_bytes = BM * F16_STRIDE
    shared_bytes = max(ring_bytes, epilogue_bytes)

    name = f"vit_qkv_norm_e4m3_K{K}_p{part_steps}"
    p = Ptx()
    p.lines.append(f"// threads {THREADS}")
    params = [("u64", "pA"), ("u64", "pW"), ("u64", "pAux"), ("u64", "pOut"),
              ("u32", "tokens"), ("u32", "padded"), ("u32", "heads"), ("u32", "scaleWordOffset"),
              ("u64", "pWait"), ("u32", "waitExpected"), ("u64", "pSignal"), ("u64", "pError")]
    p.entry(name, params, shared_bytes, THREADS, None, dynamic_shared=True)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}

    tid = p.special("tid.x"); head = p.special("ctaid.x"); tb = p.special("ctaid.y")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    zero32 = p.imm32(0)

    pWaitOn = p.setp("ne.u64", P["pWait"], "0")
    sync_wait(p, P["pWait"], zero32, zero32, P["waitExpected"], lane, pWaitOn, warp, error64=P["pError"])

    blockRow = p.shl32(tb, 7)                 # 128 * tb
    colBase = p.mul32(head, p.imm32(96))      # head * 96
    Nmatrix = p.mul32(P["heads"], p.imm32(96))
    rowsMinus1 = p.sub32(P["tokens"], p.imm32(1))
    wStep = p.shl32(Nmatrix, 5)               # Nmatrix * 32 bytes per k32 step
    wStep64 = p.widen(wStep)

    # ---- A cp.async descriptors: 256 chunks (2 per thread, exact)
    aCopies = []
    for i in range(2):
        c = p.add32(tid, i * THREADS)
        aRow = p.shr32(c, 1); aChunk = p.and32(c, 1)
        aPch = p.xor32(aChunk, p.and32(p.shr32(aRow, 2), 1))
        dst = p.add32(smem, p.add32(p.shl32(aRow, 5), p.shl32(aPch, 4)))
        gRow = p.add32(blockRow, aRow)
        gRowC = p.selp32(p.setp("lt.u32", gRow, P["tokens"]), gRow, rowsMinus1)
        src = p.add64(P["pA"], p.widen(p.add32(p.mul32(gRowC, p.imm32(K)), p.shl32(aChunk, 4))))
        aCopies.append((dst, src))

    # ---- B cp.async descriptors: 192 chunks (2 per thread, second predicated < 192)
    bCopies = []
    for i in range(2):
        c = p.add32(tid, i * THREADS)
        pv = p.setp("lt.u32", c, 192) if i == 1 else None
        n = p.shr32(c, 1); bChunk = p.and32(c, 1)
        bPch = p.xor32(bChunk, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(smem, p.add32(p.imm32(A_BYTES), p.add32(p.shl32(n, 5), p.shl32(bPch, 4))))
        wRow = p.add32(colBase, n)
        src = p.add64(P["pW"], p.widen(p.add32(p.shl32(wRow, 5), p.shl32(bChunk, 4))))
        r = p.reg("b64"); p.emit(f"mov.b64 {r}, {src};")
        bCopies.append((dst, r, pv))

    cp_op = "cp.async.cg.shared.global.L2::256B"

    def issue_stage(slot, stepIdx):
        off = slot * STAGE_BYTES
        for dst, src in aCopies:
            p.emit(f"{cp_op} [{dst}+{off}], [{src}+{32 * stepIdx}], 16;")
        for dst, ptr, pv in bCopies:
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}{cp_op} [{dst}+{off}], [{ptr}], 16;")
            p.emit(f"add.u64 {ptr}, {ptr}, {wStep64};")
        p.emit("cp.async.commit_group;")

    # ---- ldmatrix addresses: warp owns 16 rows in half 0 (m=0) and 16 rows in half 1 (m=1, +2048 B)
    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPchL = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLane = p.add32(smem, p.add32(p.shl32(p.add32(aRowL, p.shl32(warp, 4)), 5), p.shl32(aPchL, 4)))
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPchL = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLane = p.add32(smem, p.add32(p.imm32(A_BYTES), p.add32(p.shl32(bNL, 5), p.shl32(bPchL, 4))))

    for s in range(stages - 1):
        issue_stage(s, s)

    acc = [[zero_tile(p) for _ in range(12)] for _ in range(MT)]
    use_part = part_steps < steps
    total = [[zero_tile(p) for _ in range(12)] for _ in range(MT)] if use_part else None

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
        A = [ldm4(p, f"{aLane}+{off + 2048 * m}") for m in range(MT)]
        r = ldm4(p, f"{bLane}+{off}")
        for i2 in range(6):
            if i2 + 1 < 6:
                rn = ldm4(p, f"{bLane}+{off + (i2 + 1) * 512}")
            for m in range(MT):
                mma_e4(p, acc[m][2 * i2], A[m], (r[0], r[1]), acc[m][2 * i2])
                mma_e4(p, acc[m][2 * i2 + 1], A[m], (r[2], r[3]), acc[m][2 * i2 + 1])
            if i2 + 1 < 6:
                r = rn
        if use_part and ((step + 1) % part_steps == 0):
            firstP = (step + 1) == part_steps
            moreP = (step + 1) < steps
            for m in range(MT):
                for jn in range(12):
                    for h in range(2):
                        if firstP:
                            p.emit(f"mov.b32 {total[m][jn][h]}, {acc[m][jn][h]};")
                        else:
                            s2 = hadd2(p, total[m][jn][h], acc[m][jn][h])
                            p.emit(f"mov.b32 {total[m][jn][h]}, {s2};")
                        if moreP:
                            p.emit(f"mov.b32 {acc[m][jn][h]}, 0;")

    res = total if use_part else acc
    p.emit("bar.sync 0;")

    # ---- Stage 128 x 96 f16 result into smem [row][F16_STRIDE]
    for m in range(MT):
        for h in range(2):
            rowL = p.add32(p.shl32(warp, 4), p.add32(g, p.imm32(64 * m + 8 * h)))
            rowBase = p.add32(smem, p.add32(p.mul32(rowL, p.imm32(F16_STRIDE)), p.shl32(t, 2)))
            for j in range(12):
                p.emit(f"st.shared.b32 [{rowBase}+{16 * j}], {res[m][j][h]};")
    p.emit("bar.sync 0;")

    # ---- All 128 threads normalize Q/K and quantize V of token blockRow + tid in parallel!
    learned = p.reg("f32")
    p.emit(f"ld.global.nc.f32 {learned}, [{p.add64(P['pAux'], p.widen(p.shl32(p.add32(P['scaleWordOffset'], head), 2)))}];")
    learnedH = p.reg("f16"); p.emit(f"cvt.rn.f16.f32 {learnedH}, {learned};")
    learned2 = pack16(p, learnedH, learnedH)
    hs2 = imm(p, "0x45A845A8")

    headRows = p.mul32(head, P["padded"])
    planeBytes = p.mul32(p.mul32(P["heads"], P["padded"]), p.imm32(32))

    token = p.add32(blockRow, tid)
    inPad = p.setp("lt.u32", token, P["padded"])
    valid = p.setp("lt.u32", token, P["tokens"])

    rowSmem = p.add32(smem, p.mul32(tid, p.imm32(F16_STRIDE)))

    def load_smem_part(part):
        w = []
        for c in range(4):
            r = p.regs("b32", 4)
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{rowSmem}+{64 * part + 16 * c}];")
            w += r
        return w

    wq = load_smem_part(0); wk = load_smem_part(1); wv = load_smem_part(2)
    qc = vit_quantize(p, wq, vit_norm(p, wq), True, hs2, learned2, zero32)
    kc = vit_quantize(p, wk, vit_norm(p, wk), False, hs2, learned2, zero32)
    vc = [pack16(p, cvt_e4x2(p, wv[2 * i]), cvt_e4x2(p, wv[2 * i + 1])) for i in range(8)]
    qc = [p.selp32(valid, c, zero32) for c in qc]
    kc = [p.selp32(valid, c, zero32) for c in kc]
    vc = [p.selp32(valid, c, zero32) for c in vc]

    rowIndex = p.add32(headRows, token)
    qAddr = p.add64(P["pOut"], p.widen(p.shl32(rowIndex, 5)))
    kAddr = p.add64(qAddr, p.widen(planeBytes))
    for c in range(2):
        p.emit(f"@{inPad} st.global.v4.b32 [{qAddr}+{16 * c}], {{{qc[4 * c]}, {qc[4 * c + 1]}, {qc[4 * c + 2]}, {qc[4 * c + 3]}}};")
        p.emit(f"@{inPad} st.global.v4.b32 [{kAddr}+{16 * c}], {{{kc[4 * c]}, {kc[4 * c + 1]}, {kc[4 * c + 2]}, {kc[4 * c + 3]}}};")

    # Wait until all 128 threads finished reading f16 QKV from smem, then transpose BOTH 64-token halves into smem[0..4096)!
    p.emit("bar.sync 0;")
    halfIdx = p.shr32(tid, 6)    # 0 or 1
    t64 = p.and32(tid, 63)       # 0..63
    kp = key_position(p, t64)
    vtDst = p.add32(smem, p.add32(p.shl32(halfIdx, 11), kp))
    for i in range(8):
        for b in range(4):
            byte = p.reg("b32")
            if b == 0: p.emit(f"mov.b32 {byte}, {vc[i]};")
            else: p.emit(f"shr.u32 {byte}, {vc[i]}, {8 * b};")
            p.emit(f"st.shared.u8 [{vtDst}+{(4 * i + b) * 64}], {byte};")
    p.emit("bar.sync 0;")

    # Coalesced 16-byte global stores of V^T for both 64-token halves (32 dims x 4 chunks = 128 threads/half)
    vDim = p.shr32(tid, 2); vChunk = p.and32(tid, 3)
    vBase = p.add64(P["pOut"], p.widen(p.shl32(planeBytes, 1)))
    vHeadDim = p.add32(p.mul32(headRows, p.imm32(32)), p.mul32(vDim, P["padded"]))
    for m in range(MT):
        halfRow = p.add32(blockRow, p.imm32(64 * m))
        okHalf = p.setp("lt.u32", halfRow, P["padded"]) if m > 0 else None
        r = p.regs("b32", 4)
        p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{p.add32(smem, p.add32(p.imm32(2048 * m), p.add32(p.shl32(vDim, 6), p.shl32(vChunk, 4))))}];")
        vOff = p.add32(vHeadDim, p.add32(halfRow, p.shl32(vChunk, 4)))
        pred = f"@{okHalf} " if okHalf else ""
        p.emit(f"{pred}st.global.v4.b32 [{p.add64(vBase, p.widen(vOff))}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    pSignalOn = p.setp("ne.u64", P["pSignal"], "0")
    sync_signal(p, [P["pSignal"]], tid, pSignalOn)
    p.emit("ret;")
    return name, p.finish(), shared_bytes


if __name__ == "__main__":
    K = int(sys.argv[1])
    part_steps = int(sys.argv[2])
    out = sys.argv[3]
    stages = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    name, text, shared = generate(K, part_steps, stages)
    open(out, "w").write(text)
    print(name, shared)
