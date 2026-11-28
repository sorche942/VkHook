"""QKV projection + cosine normalization + 8x8 window attention for (window, head) items in PTX.

2-windows-per-CTA persistent loop (same head for both windows since grid is a multiple of heads):
- Halves Wqkv weight ldmatrix.x4 on K=64/128 (resident) and halves Wqkv L2/DRAM bandwidth + ldmatrix on K=256/512!
- Single bar.sync per k32 step (eliminates second barrier per step).
- Zero-shuffle P*V via key_pos VTS layout + aligned 16-bit st.shared.b16 (eliminates 16 shfl.sync + 16 st.shared.u8).
- cp.async.cg.shared.global.L2::256B and skips signal fence/bar.sync completely when unchained.

python qkv_e4m3.py <C> out.ptx [maxregs]
"""
import sys
from ptxgen import Ptx
from swin import *

THREADS = 128
STAGES = 2
B_BYTES = 96 * 32              # one k32 step of the head's B tiles: [96 n][32 B]
A_BYTES = 2 * 64 * 32          # TWO windows' A tiles per k32 step: [2][64 tokens][32 B]
STEP_BYTES = B_BYTES + A_BYTES
RESIDENT_STEPS = 4             # K <= 128: head weights stay in shared (6 / 12 KB)


def key_pos(p, phys):
    """Map physical token index (0..63) to key column matching zero-shuffle pack_c_to_a(P)."""
    return p.or32(
        p.or32(p.and32(phys, p.imm32(48)), p.shl32(p.shr32(p.and32(phys, 7), 1), 2)),
        p.or32(p.and32(phys, 1), p.shl32(p.shr32(p.and32(phys, 15), 3), 1)),
    )


def pack_c_to_a(p, tiles):
    """Zero-shuffle 16x32 C-fragment -> A-fragment (matches key_pos VTS layout)."""
    q = [[b16_to_b32(p, cvt_e4x2(p, tiles[j][h])) for h in range(2)] for j in range(4)]
    return [
        prmt(p, q[0][0], q[1][0], "0x5410"),
        prmt(p, q[0][1], q[1][1], "0x5410"),
        prmt(p, q[2][0], q[3][0], "0x5410"),
        prmt(p, q[2][1], q[3][1], "0x5410"),
    ]


def generate(C, max_regs=None):
    assert C % 32 == 0
    steps = C // 32
    stages = min(STAGES, steps)
    resident = steps <= RESIDENT_STEPS
    # shared map: [resident W] A ring (or W+A ring) | 2 x (KROWS 2KB + VTS 2KB) | 4 x 512B STG
    A_BASE, A_STRIDE = (steps * B_BYTES, A_BYTES) if resident else (B_BYTES, STEP_BYTES)
    KROWS = A_BASE + stages * A_STRIDE if resident else stages * STEP_BYTES
    KV_SLOT = 4096                 # 2048 KROWS + 2048 VTS per window
    STG = KROWS + 2 * KV_SLOT
    SHARED_BYTES = STG + 4 * 512
    name = f"qkv_e4m3_K{C}"
    p = Ptx()
    p.lines.append(f"// threads {THREADS}")
    params = [("u64", "pState"), ("u64", "pWqkv"), ("u64", "pPrior"), ("u64", "pAux"), ("u64", "pOut"),
              ("u32", "width"), ("u32", "height"), ("u32", "shiftX"), ("u32", "shiftY"), ("u32", "windowsX"),
              ("u32", "scaleWord"), ("u32", "windowCount"), ("u32", "itemCount"),
              ("u64", "pWait"), ("u64", "pSignal"), ("u32", "waitMul"), ("u32", "waitGroupRows"), ("u64", "pError")]
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs, dynamic_shared=True)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}
    tid = p.special("tid.x"); ctaid = p.special("ctaid.x"); nctaid = p.special("nctaid.x")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    zero = imm(p, 0)
    exp_k = ExpConsts(p)
    cp_op = "cp.async.cg.shared.global.L2::256B"

    # ---- lane constants
    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPch = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLaneOff = p.add32(p.shl32(bNL, 5), p.shl32(bPch, 4))
    ringB = p.add32(smem, bLaneOff)
    kLane = p.add32(p.add32(smem, KROWS), bLaneOff)
    vSwz = p.and32(p.shr32(bNL, 1), 3)
    vLane = [p.add32(p.add32(smem, KROWS + 2048), p.add32(p.shl32(bNL, 6), p.shl32(p.xor32(p.xor32(bChunkL, p.imm32(2 * st)), vSwz), 4)))
             for st in range(2)]

    # K rows / key_pos VTS publication (aligned 16-bit st.shared.b16 via intra-warp shfl_xor(4))
    phys = [tiled_token_regs(p, p.add32(p.shl32(warp, 4), p.add32(g, p.imm32(8 * h)))) for h in range(2)]
    kBase = []
    for h in range(2):
        swz = p.and32(p.shr32(phys[h], 2), 1)
        kBase.append([p.add32(p.add32(smem, KROWS), p.add32(p.shl32(phys[h], 5), p.add32(p.shl32(p.xor32(p.imm32(c), swz), 4), p.shl32(t, 1)))) for c in range(2)])

    gEvenBase = p.and32(g, 6)
    dOff = p.add32(p.shl32(t, 1), p.and32(g, 1))
    pGodd = p.setp("ne.u32", p.and32(g, 1), 0)
    vSel1 = p.selp32(pGodd, imm(p, "0x0051"), imm(p, "0x0040"))
    vBase = []
    for h in range(2):
        physEven = tiled_token_regs(p, p.add32(p.shl32(warp, 4), p.add32(gEvenBase, p.imm32(8 * h))))
        kp = key_pos(p, physEven)
        chunkSwz = p.xor32(p.shr32(kp, 4), t)
        vBase.append(p.add32(p.add32(smem, KROWS + 2048), p.add32(p.shl32(dOff, 6), p.add32(p.shl32(chunkSwz, 4), p.and32(kp, 15)))))

    # A tile chunk of this thread (1 per window per step)
    aTok = p.shr32(tid, 1); aHalf = p.and32(tid, 1)
    aTokX = p.and32(aTok, 7); aTokY = p.shr32(aTok, 3)
    aDstA = p.add32(smem, p.add32(p.imm32(A_BASE), p.add32(p.shl32(aTok, 5), p.shl32(p.xor32(aHalf, p.and32(p.shr32(aTok, 2), 1)), 4))))
    aDstB = p.add32(aDstA, p.imm32(2048))
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPch = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLaneA = p.add32(smem, p.add32(p.imm32(A_BASE), p.add32(p.shl32(p.add32(aRowL, p.shl32(warp, 4)), 5), p.shl32(aPch, 4))))
    aLaneB = p.add32(aLaneA, p.imm32(2048))

    # B copies: 192 chunks per step (2 per thread)
    copies = []
    for i in range(2):
        c = p.add32(tid, i * THREADS)
        pv = p.setp("lt.u32", c, 192) if i == 1 else None
        n = p.shr32(c, 1); half = p.and32(c, 1)
        pch = p.xor32(half, p.and32(p.shr32(n, 2), 1))
        dst = p.add32(smem, p.add32(p.shl32(n, 5), p.shl32(pch, 4)))
        copies.append((dst, p.shl32(c, 4), pv))

    # output staging / store lane
    stgWarp = p.add32(p.add32(smem, STG), p.shl32(warp, 9))
    stgOut = p.add32(stgWarp, p.add32(p.shl32(g, 5), p.shl32(t, 1)))
    ldRow = p.shr32(lane, 1); ldPart = p.and32(lane, 1)
    stgRead = p.add32(stgWarp, p.add32(p.shl32(ldRow, 5), p.shl32(ldPart, 4)))
    priorRowOff = p.add32(p.shl32(p.add32(p.shl32(warp, 4), g), 7), p.shl32(t, 2))

    # ================= persistent 2-window item loop
    heads = C // 32
    headShift = heads.bit_length() - 1
    assert 1 << headShift == heads
    windowsXRcp = rcp_f32(p, P["windowsX"])
    rowsTotal = p.mul32(P["width"], P["height"])
    pWaitOn = p.setp("ne.u64", P["pWait"], 0)
    pSignalOn = p.setp("ne.u64", P["pSignal"], 0)
    stride2 = p.shl32(nctaid, 1)

    def geometry(itemReg):
        gm = {}
        gm["head"] = p.and32(itemReg, heads - 1)
        window = p.shr32(itemReg, headShift)
        wy, wx = fast_divmod(p, window, P["windowsX"], windowsXRcp)
        gm["windowX"] = p.sub32(p.shl32(wx, 3), P["shiftX"]); gm["windowY"] = p.sub32(p.shl32(wy, 3), P["shiftY"])
        xa = p.add32(gm["windowX"], aTokX); ya = p.add32(gm["windowY"], aTokY)
        pvx = p.setp("lt.u32", xa, P["width"]); pvy = p.setp("lt.u32", ya, P["height"])
        pv = p.reg("pred"); p.emit(f"and.pred {pv}, {pvx}, {pvy};")
        pixel = p.mad32(ya, P["width"], xa)
        off = p.selp32(pv, p.add32(p.mul32(pixel, C), p.shl32(aHalf, 4)), p.imm32(0))
        gm["aSrc"] = p.add64(P["pState"], p.widen(off))
        gm["aSize"] = p.selp32(pv, p.imm32(16), p.imm32(0))
        gm["wHead"] = p.add64(P["pWqkv"], p.widen(p.mul32(gm["head"], 96 * 32)))
        gm["wy"] = wy
        yTop = gm["windowY"]
        y0 = p.selp32(p.setp("gt.s32", p.imm32(0), yTop), p.imm32(0), yTop)
        y1 = p.add32(yTop, 7)
        hm1 = p.sub32(P["height"], 1)
        y1 = p.selp32(p.setp("gt.u32", y1, hm1), hm1, y1)
        gm["band0"] = p.shr32(y0, 3); gm["band1"] = p.shr32(y1, 3)
        return gm

    def wait_item(gm, guard=None):
        g2 = pWaitOn
        if guard is not None:
            g2 = p.reg("pred"); p.emit(f"and.pred {g2}, {pWaitOn}, {guard};")
        sync_wait(p, P["pWait"], gm["band0"], gm["band1"], lambda b: band_expected(p, b, P["width"], rowsTotal, P["waitMul"], P["waitGroupRows"]), lane, g2, warp, error64=P["pError"])

    def weight_copies(gm, stageOffset, step, guard):
        for dst, srcOff, pv in copies:
            saddr = p.add32(dst, p.imm32(stageOffset))
            gaddr = p.add64(gm["wHead"], p.widen(p.add32(srcOff, p.imm32(step * 3 * C * 32))))
            if pv is not None and guard is not None:
                pred = p.reg("pred"); p.emit(f"and.pred {pred}, {pv}, {guard};")
                p.emit(f"@{pred} {cp_op} [{saddr}], [{gaddr}], 16;")
            elif pv is not None:
                p.emit(f"@{pv} {cp_op} [{saddr}], [{gaddr}], 16;")
            elif guard is not None:
                p.emit(f"@{guard} {cp_op} [{saddr}], [{gaddr}], 16;")
            else:
                p.emit(f"{cp_op} [{saddr}], [{gaddr}], 16;")

    def issue_weights(gm, guard=None):
        for step in range(steps): weight_copies(gm, step * B_BYTES, step, guard)

    def issue_stage(gmA, gmB, pB, stageIndex, step, guard=None):
        if not resident: weight_copies(gmA, stageIndex * STEP_BYTES, step, guard)
        saddrA = p.add32(aDstA, p.imm32(stageIndex * A_STRIDE))
        gaddrA = p.add64(gmA["aSrc"], p.widen(p.imm32(32 * step)))
        predA = f"@{guard} " if guard is not None else ""
        p.emit(f"{predA}{cp_op} [{saddrA}], [{gaddrA}], 16, {gmA['aSize']};")
        saddrB = p.add32(aDstB, p.imm32(stageIndex * A_STRIDE))
        gaddrB = p.add64(gmB["aSrc"], p.widen(p.imm32(32 * step)))
        if guard is not None:
            predB = p.reg("pred"); p.emit(f"and.pred {predB}, {guard}, {pB};")
        else:
            predB = pB
        p.emit(f"@{predB} {cp_op} [{saddrB}], [{gaddrB}], 16, {gmB['aSize']};")
        p.emit("cp.async.commit_group;")

    def carry_regs():
        return {"head": p.reg("b32"), "windowX": p.reg("b32"), "windowY": p.reg("b32"), "wy": p.reg("b32"),
                "aSrc": p.reg("b64"), "aSize": p.reg("b32"), "wHead": p.reg("b64")}

    def carry_assign(dst, gm):
        for k in ("head", "windowX", "windowY", "wy", "aSize"): p.emit(f"mov.b32 {dst[k]}, {gm[k]};")
        p.emit(f"mov.b64 {dst['aSrc']}, {gm['aSrc']};")
        p.emit(f"mov.b64 {dst['wHead']}, {gm['wHead']};")

    item = p.reg("b32"); p.emit(f"mov.u32 {item}, {ctaid};")
    pItem = p.setp("lt.u32", item, P["itemCount"])
    endL = p.label("END"); loopL = p.label("ITEM")
    p.emit(f"@!{pItem} bra {endL};")

    itemB0 = p.add32(item, nctaid)
    pB0 = p.setp("lt.u32", itemB0, P["itemCount"])
    gmA0 = geometry(item)
    gmB0 = geometry(itemB0)
    wait_item(gmA0)
    wait_item(gmB0, pB0)
    if resident: issue_weights(gmA0)
    issue_stage(gmA0, gmB0, pB0, 0, 0)
    carriedA = carry_regs(); carriedB = carry_regs()
    carry_assign(carriedA, gmA0); carry_assign(carriedB, gmB0)
    hasB = p.reg("b32"); p.emit(f"selp.b32 {hasB}, 1, 0, {pB0};")

    priorRegs = [[p.reg("b32"), p.reg("b32")] for _ in range(8)]
    scaleF = p.reg("f32")
    priorHead = p.reg("b32"); p.emit(f"mov.u32 {priorHead}, 0xffffffff;")

    def store_kv(accW, slotOff, scale2):
        qn = normalize(p, accW[0:4], li, zero, scale2)
        kn = normalize(p, accW[4:8], li, zero)
        mq = acc_to_a(p, qn, li)
        for h in range(2):
            for j in range(4):
                hc = cvt_e4x2(p, kn[j][h])
                p.emit(f"st.shared.b16 [{kBase[h][j >> 1]}+{slotOff + 8 * (j & 1)}], {hc};")
                vc = cvt_e4x2(p, accW[8 + j][h])
                w0 = b16_to_b32(p, vc)
                w1 = shfl_xor(p, w0, 4)
                a = p.selp32(pGodd, w1, w0); b = p.selp32(pGodd, w0, w1)
                h16 = b32_to_b16(p, prmt(p, a, b, vSel1))
                p.emit(f"st.shared.b16 [{vBase[h]}+{slotOff + 512 * j}], {h16};")
        return mq

    def attend_and_store(mq, gmT, slotOff, pValid=None):
        s = []
        for m in range(8):
            c0 = p.reg("b32"); p.emit(f"mov.b32 {c0}, {priorRegs[m][0]};")
            c1 = p.reg("b32"); p.emit(f"mov.b32 {c1}, {priorRegs[m][1]};")
            s.append([c0, c1])
        r = ldm4(p, p.add32(kLane, slotOff))
        for m2 in range(4):
            if m2 + 1 < 4: rn = ldm4(p, p.add32(kLane, slotOff + (m2 + 1) * 512))
            mma_e4(p, s[2 * m2], mq, (r[0], r[1]), s[2 * m2])
            mma_e4(p, s[2 * m2 + 1], mq, (r[2], r[3]), s[2 * m2 + 1])
            if m2 + 1 < 4: r = rn
        w = softmax(p, s, li, exp_k)
        pa = [pack_c_to_a(p, w[0:4]), pack_c_to_a(p, w[4:8])]
        o = [zero_tile(p) for _ in range(4)]
        for st in range(2):
            for d2 in range(2):
                rv = ldm4(p, p.add32(vLane[st], slotOff + d2 * 1024))
                mma_e4(p, o[2 * d2], pa[st], (rv[0], rv[1]), o[2 * d2])
                mma_e4(p, o[2 * d2 + 1], pa[st], (rv[2], rv[3]), o[2 * d2 + 1])
        for j in range(4):
            for h in range(2):
                hc = cvt_e4x2(p, o[j][h])
                p.emit(f"st.shared.b16 [{stgOut}+{8 * j + 256 * h}], {hc};")
        p.emit("bar.warp.sync 0xffffffff;")
        r = p.regs("b32", 4)
        p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{stgRead}];")
        tokX = p.add32(gmT["windowX"], p.and32(ldRow, 7)); tokY = p.add32(gmT["windowY"], p.add32(p.shl32(warp, 1), p.shr32(lane, 4)))
        pvx2 = p.setp("lt.u32", tokX, P["width"]); pvy2 = p.setp("lt.u32", tokY, P["height"])
        pv = p.reg("pred"); p.emit(f"and.pred {pv}, {pvx2}, {pvy2};")
        if pValid is not None:
            p.emit(f"and.pred {pv}, {pv}, {pValid};")
        pixel = p.mad32(tokY, P["width"], tokX)
        addr = p.add64(P["pOut"], p.widen(p.add32(p.mul32(pixel, C), p.add32(p.shl32(gmT["head"], 5), p.shl32(ldPart, 4)))))
        p.emit(f"@{pv} st.global.v4.b32 [{addr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    p.emit(f"{loopL}:")
    gmA = carriedA; gmB = carriedB
    pB = p.setp("ne.u32", hasB, 0)
    head = gmA["head"]
    pSameHead = p.setp("eq.u32", head, priorHead)
    priorDone = p.label("PRIOR")
    p.emit(f"@{pSameHead} bra.uni {priorDone};")
    priorLane = p.add64(P["pPrior"], p.widen(p.add32(p.shl32(head, 13), priorRowOff)))
    for m in range(8):
        p.emit(f"ld.global.nc.b32 {priorRegs[m][0]}, [{priorLane}+{16 * m}];")
        p.emit(f"ld.global.nc.b32 {priorRegs[m][1]}, [{priorLane}+{1024 + 16 * m}];")
    scaleAddr = p.add64(P["pAux"], p.widen(p.shl32(p.add32(P["scaleWord"], head), 2)))
    p.emit(f"ld.global.nc.f32 {scaleF}, [{scaleAddr}];")
    p.emit(f"mov.u32 {priorHead}, {head};")
    p.emit(f"{priorDone}:")

    accA = [zero_tile(p) for _ in range(12)]
    accB = [zero_tile(p) for _ in range(12)]
    for step in range(steps):
        stageIndex = step & 1
        p.emit("cp.async.wait_group 0;")
        p.emit("bar.sync 0;")
        if step + 1 < steps:
            issue_stage(gmA, gmB, pB, stageIndex ^ 1, step + 1)
        aA = ldm4(p, p.add32(aLaneA, stageIndex * A_STRIDE))
        aB = ldm4(p, p.add32(aLaneB, stageIndex * A_STRIDE))
        base = p.add32(ringB, step * B_BYTES if resident else stageIndex * STEP_BYTES)
        r = ldm4(p, base)
        for i2 in range(6):
            if i2 + 1 < 6: rn = ldm4(p, p.add32(base, (i2 + 1) * 512))
            mma_e4(p, accA[2 * i2], aA, (r[0], r[1]), accA[2 * i2])
            mma_e4(p, accB[2 * i2], aB, (r[0], r[1]), accB[2 * i2])
            mma_e4(p, accA[2 * i2 + 1], aA, (r[2], r[3]), accA[2 * i2 + 1])
            mma_e4(p, accB[2 * i2 + 1], aB, (r[2], r[3]), accB[2 * i2 + 1])
            if i2 + 1 < 6: r = rn

    scaleH = p.reg("f16"); p.emit(f"cvt.rn.f16.f32 {scaleH}, {scaleF};")
    scale2 = pack16(p, scaleH, scaleH)
    mqA = store_kv(accA, 0, scale2)
    mqB = store_kv(accB, KV_SLOT, scale2)
    p.emit("bar.sync 0;")

    # Prefetch next pair while attention runs (ring is now free!)
    nextItemA = p.add32(item, stride2)
    nextItemB = p.add32(nextItemA, nctaid)
    pNextA = p.setp("lt.u32", nextItemA, P["itemCount"])
    pNextB = p.setp("lt.u32", nextItemB, P["itemCount"])
    gmNA = geometry(nextItemA)
    gmNB = geometry(nextItemB)
    wait_item(gmNA, pNextA)
    wait_item(gmNB, pNextB)
    if resident:
        pReload = p.setp("ne.u32", gmNA["head"], head)
        p.emit(f"and.pred {pReload}, {pReload}, {pNextA};")
        issue_weights(gmNA, pReload)
    issue_stage(gmNA, gmNB, pNextB, 0, 0, pNextA)

    attend_and_store(mqA, gmA, 0)
    skipB = p.label("SKIPB")
    p.emit(f"@!{pB} bra.uni {skipB};")
    attend_and_store(mqB, gmB, KV_SLOT, pB)
    p.emit(f"{skipB}:")

    # Skip fence + bar.sync completely when unchained!
    sigDone = p.label("SIGDONE")
    p.emit(f"@!{pSignalOn} bra.uni {sigDone};")
    p.emit("fence.acq_rel.gpu;")
    p.emit("bar.sync 0;")
    pT0 = p.setp("eq.u32", tid, 0)
    p.emit(f"@!{pT0} bra {sigDone};")
    sigAddrA = p.add64(P["pSignal"], p.widen(p.shl32(gmA["wy"], 2)))
    p.emit(f"red.release.gpu.global.add.u32 [{sigAddrA}], 1;")
    sigAddrB = p.add64(P["pSignal"], p.widen(p.shl32(gmB["wy"], 2)))
    p.emit(f"@{pB} red.release.gpu.global.add.u32 [{sigAddrB}], 1;")
    p.emit(f"{sigDone}:")

    carry_assign(carriedA, gmNA); carry_assign(carriedB, gmNB)
    p.emit(f"selp.b32 {hasB}, 1, 0, {pNextB};")
    p.emit(f"mov.u32 {item}, {nextItemA};")
    p.emit(f"@{pNextA} bra {loopL};")
    p.emit(f"{endL}:")
    p.emit("ret;")
    return name, p.finish(), SHARED_BYTES


if __name__ == "__main__":
    C, out = int(sys.argv[1]), sys.argv[2]
    max_regs = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) else None
    name, text, shared = generate(C, max_regs)
    open(out, "w").write(text)
    print(name, shared)
