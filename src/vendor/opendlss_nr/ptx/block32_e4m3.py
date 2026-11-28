"""Fused 32-channel Swin block (blocks 0-4, 66-70) in PTX: 2-windows-per-warp with host-permuted zero-shuffle
boundaries and asynchronous shared-memory input prefetch.

One workgroup = 4 warps = two 8x8 windows processed in lockstep (winA, winB):
- Every weight ldmatrix.x4 (W1: 8, W2: 8, Wqkv: 6, Wproj: 2, Wf16: 2) is loaded once and multiplied against
  both windows, cutting weight ldmatrix traffic and bar.sync counts in half.
- Host-side perm32 column permutations on W_adapter (PRE), W2, Wqkv(V), and Wproj (plus row perm32 on W_head)
  align every accumulator tile j with the next MMA's A fragment (natural channel order): 5 of the 6 acc_to_a
  conversions collapse to 4 pack16 instructions with zero shfl.sync.
- VTS uses the 16-key key_pos permutation (as in global_attention_e4m3.py) so softmax weights pack directly
  into P*V A fragments with zero shfl.sync and 16-bit aligned shared stores.
- For pre/plain/pool variants, the next window pair's inputs stream into a 4 KB prefetch buffer in shared
  memory via cp.async.cg.shared.global.L2::256B while the current pair computes (zero extra registers).
- Dynamic shared memory unlocks >48 KB/SM occupancy on Ada and Blackwell.

python block32_e4m3.py <flags> out.ptx [maxregs]      flags: sum of E4=2 PRE=8 POST=16 HEAD=32 POOL=64 UPRES=128
"""
import sys
from ptxgen import Ptx
from swin import *

F_OUT_E4, F_PRE, F_POST, F_HEAD, F_POOL, F_UPRES = 2, 8, 16, 32, 64, 128

W1S, W2S, WQKVS, WPROJS = 0, 4096, 8192, 11264
WF16S = 12288
THREADS = 128


def key_pos(p, k):
    """16-key permutation matching global_attention_e4m3.py so softmax tiles pack straight into P*V A fragments."""
    return p.or32(
        p.or32(p.and32(k, p.imm32(0xffffffe0 | 16)), p.shl32(p.shr32(p.and32(k, 7), 1), 2)),
        p.or32(p.and32(k, 1), p.shl32(p.shr32(p.and32(k, 15), 3), 1)),
    )


def pack_c_to_a(p, tiles, zero=None):
    """Four perm32-ordered C tiles (16 x 32 f16) -> natural-order E4M3 A fragment with ZERO shuffles."""
    c = []
    for j in range(4):
        row = []
        for h in range(2):
            v = tiles[j][h]
            if zero is not None:
                v = nanzero(p, v, zero)
            row.append(cvt_e4x2(p, v))
        c.append(row)
    return [pack16(p, c[0][0], c[1][0]), pack16(p, c[0][1], c[1][1]),
            pack16(p, c[2][0], c[3][0]), pack16(p, c[2][1], c[3][1])]


def generate(flags, max_regs=None):
    pre, post, upres = bool(flags & F_PRE), bool(flags & F_POST), bool(flags & F_UPRES)
    head, pool, outE4 = bool(flags & F_HEAD), bool(flags & F_POOL), bool(flags & F_OUT_E4)
    assert pre + post + upres <= 1
    has_wf16 = pre or head
    kv_base = WF16S + (1024 if has_wf16 else 0)
    # Two windows' K/V buffers: winA at kv_base (4 KB), winB at kv_base + 4096 (4 KB).
    # stg_base aliases kv_base (never live at the same time!), cutting SMEM to <=24 KB (4 CTAs/SM!).
    stg_base = kv_base
    stg_warp = 1280 if (post or upres) else (640 if pool else 512)
    # Prefetch input buffer in smem for pre/plain/pool (2 windows x 2 KB = 4 KB)
    use_cp_prefetch = not (post or upres)
    pref_base = kv_base + 8192
    shared_bytes = pref_base + (4096 if use_cp_prefetch else 0)

    name = f"block32_e4m3_f{flags}"
    p = Ptx()
    params = [("u64", "pState"), ("u64", "pLow"), ("u64", "pW1"), ("u64", "pW2"), ("u64", "pWqkv"), ("u64", "pWproj"),
              ("u64", "pAux"), ("u64", "pPrior"), ("u64", "pOutE4"), ("u64", "pOut2"), ("u64", "pWf16"),
              ("u32", "width"), ("u32", "height"), ("u32", "shiftX"), ("u32", "shiftY"), ("u32", "windowsX"),
              ("u32", "windowCount"), ("u32", "auxFfnHalf"), ("u32", "auxAttnHalf"), ("u32", "scaleWord"),
              ("u32", "auxInputHalf"), ("u32", "auxAdapterHalf"), ("u32", "lowWidth"),
              ("u64", "pWait"), ("u32", "waitExpected"), ("u32", "waitShiftY"), ("u32", "waitScale"), ("u64", "pSignal"), ("u64", "pError")]
    p.entry(name, params, shared_bytes, THREADS, max_regs, dynamic_shared=True)
    P = {n: (p.load_param_u64(n) if t == "u64" else p.load_param_u32(n)) for t, n in params}
    tid = p.special("tid.x"); ctaid = p.special("ctaid.x"); nctaid = p.special("nctaid.x")
    lane = p.and32(tid, 31); warp = p.shr32(tid, 5)
    li = LaneInfo(p, lane)
    g, t = li.g, li.t
    smem = p.shared_addr(p.imm32(0))
    zero = imm(p, 0)
    silu_k = SiluConsts(p)
    exp_k = ExpConsts(p)

    # ---- stage shared weights once
    def stage_e4_rows(src, dstBase, chunks):
        for i in range((chunks + THREADS - 1) // THREADS):
            c = p.add32(tid, i * THREADS)
            pv = p.setp("lt.u32", c, chunks) if chunks % THREADS else None
            row = p.shr32(c, 1); chunk = p.and32(c, 1)
            pch = p.xor32(chunk, p.and32(p.shr32(row, 2), 1))
            dst = p.add32(p.add32(smem, dstBase), p.add32(p.shl32(row, 5), p.shl32(pch, 4)))
            gaddr = p.add64(src, p.widen(p.shl32(c, 4)))
            r = p.regs("b32", 4)
            pred = f"@{pv} " if pv else ""
            p.emit(f"{pred}ld.global.nc.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{gaddr}];")
            p.emit(f"{pred}st.shared.v4.b32 [{dst}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")

    stage_e4_rows(P["pW1"], W1S, 256)
    stage_e4_rows(P["pW2"], W2S, 256)
    stage_e4_rows(P["pWqkv"], WQKVS, 192)
    stage_e4_rows(P["pWproj"], WPROJS, 64)
    if pre:
        n = p.shr32(tid, 2); kq = p.and32(tid, 3)
        hs = []
        for i in range(4):
            k = p.add32(p.shl32(kq, 2), i)
            addr = p.add64(P["pWf16"], p.widen(p.shl32(p.add32(p.shl32(k, 5), n), 1)))
            h = p.reg("b16"); p.emit(f"ld.global.nc.b16 {h}, [{addr}];"); hs.append(h)
        w0 = p.reg("b32"); p.emit(f"mov.b32 {w0}, {{{hs[0]}, {hs[1]}}};")
        w1 = p.reg("b32"); p.emit(f"mov.b32 {w1}, {{{hs[2]}, {hs[3]}}};")
        pch = p.xor32(p.shr32(kq, 1), p.and32(p.shr32(n, 2), 1))
        dst = p.add32(p.add32(smem, WF16S), p.add32(p.shl32(n, 5), p.add32(p.shl32(pch, 4), p.shl32(p.and32(kq, 1), 3))))
        p.emit(f"st.shared.v2.b32 [{dst}], {{{w0}, {w1}}};")
    if head:
        n = p.shr32(tid, 3); kq = p.and32(tid, 7)
        hs = []
        for i in range(4):
            k = p.add32(p.shl32(kq, 2), i)
            addr = p.add64(P["pWf16"], p.widen(p.shl32(p.add32(p.shl32(k, 4), n), 1)))
            h = p.reg("b16"); p.emit(f"ld.global.nc.b16 {h}, [{addr}];"); hs.append(h)
        w0 = p.reg("b32"); p.emit(f"mov.b32 {w0}, {{{hs[0]}, {hs[1]}}};")
        w1 = p.reg("b32"); p.emit(f"mov.b32 {w1}, {{{hs[2]}, {hs[3]}}};")
        dst = p.add32(p.add32(smem, WF16S), p.add32(p.shl32(n, 6), p.shl32(kq, 3)))
        p.emit(f"st.shared.v2.b32 [{dst}], {{{w0}, {w1}}};")

    # ---- per-lane constants
    # Permuted accumulator tile j holds logical channels 16*(j>>1) + 4*t + 2*(j&1) (+0, +1).
    auxBase = P["pAux"]
    def aux_pairs_perm(halfOffsetReg):
        regs = []
        for j in range(4):
            chOff = p.add32(p.shl32(t, 2), p.imm32(16 * (j >> 1) + 2 * (j & 1)))
            off = p.shl32(p.add32(halfOffsetReg, chOff), 1)
            addr = p.add64(auxBase, p.widen(off))
            r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{addr}];"); regs.append(r)
        return regs
    auxFfn = aux_pairs_perm(P["auxFfnHalf"])
    auxAttn = aux_pairs_perm(P["auxAttnHalf"])
    scaleAddr = p.add64(auxBase, p.widen(p.shl32(P["scaleWord"], 2)))
    scaleF = p.reg("f32"); p.emit(f"ld.global.nc.f32 {scaleF}, [{scaleAddr}];")
    scaleH = p.reg("f16"); p.emit(f"cvt.rn.f16.f32 {scaleH}, {scaleF};")
    scale2 = pack16(p, scaleH, scaleH)

    ldRow = p.shr32(lane, 1); ldPart = p.and32(lane, 1)
    ldTokX = p.and32(ldRow, 7); ldTokY = p.add32(p.shl32(warp, 1), p.shr32(lane, 4))
    ldSw = p.and32(p.shr32(ldRow, 2), 1)
    stgWarp = p.add32(p.add32(smem, stg_base), p.mul32(warp, stg_warp))
    stgLdE4 = p.add32(stgWarp, p.add32(p.shl32(ldRow, 5), p.shl32(p.xor32(ldPart, ldSw), 4)))
    stgLdF16 = p.add32(stgWarp, p.add32(p.mul32(ldRow, 80), p.shl32(ldPart, 5)))

    l8 = p.and32(lane, 7); lm = p.shr32(lane, 3)
    aRowL = p.add32(l8, p.shl32(p.and32(lm, 1), 3)); aChunkL = p.shr32(lane, 4)
    aPch = p.xor32(aChunkL, p.and32(p.shr32(aRowL, 2), 1))
    aLaneOff = p.add32(p.shl32(aRowL, 5), p.shl32(aPch, 4))
    stgA = p.add32(stgWarp, aLaneOff)
    bNL = p.add32(l8, p.shl32(p.shr32(lane, 4), 3)); bChunkL = p.and32(lm, 1)
    bPch = p.xor32(bChunkL, p.and32(p.shr32(bNL, 2), 1))
    bLaneOff = p.add32(p.shl32(bNL, 5), p.shl32(bPch, 4))
    w1B = p.add32(p.add32(smem, W1S), bLaneOff)
    w2B = p.add32(p.add32(smem, W2S), bLaneOff)
    wqkvB = p.add32(p.add32(smem, WQKVS), bLaneOff)
    wprojB = p.add32(p.add32(smem, WPROJS), bLaneOff)
    wf16B = p.add32(p.add32(smem, WF16S), bLaneOff)

    if use_cp_prefetch:
        # Prefetch buffer: [2 windows][4 warps][16 rows][32 B] swizzled
        prefWarpA = p.add32(p.add32(smem, pref_base), p.shl32(warp, 9))
        prefWarpB = p.add32(prefWarpA, 2048)
        prefDstA = p.add32(prefWarpA, p.add32(p.shl32(ldRow, 5), p.shl32(p.xor32(ldPart, ldSw), 4)))
        prefDstB = p.add32(prefDstA, 2048)
        prefAA = p.add32(prefWarpA, aLaneOff)
        prefAB = p.add32(prefWarpB, aLaneOff)
        sw_g = p.and32(p.shr32(g, 2), 1)
        cBaseA = [p.add32(prefWarpA, p.add32(p.shl32(g, 5), p.add32(p.shl32(p.xor32(p.imm32(c), sw_g), 4), p.shl32(t, 2)))) for c in range(2)]
        cBaseB = [p.add32(cBaseA[c], 2048) for c in range(2)]
    else:
        cBaseF16Perm = p.add32(stgWarp, p.add32(p.mul32(g, 80), p.shl32(t, 3)))

    # KROWS [64 physical][32 B] swizzled + VTS [32 permuted dims][64 key_pos(physical)] swizzled
    phys = [tiled_token_regs(p, p.add32(p.shl32(warp, 4), p.add32(g, p.imm32(8 * h)))) for h in range(2)]
    kPub = []
    for h in range(2):
        swz = p.and32(p.shr32(phys[h], 2), 1)
        kPub.append([p.add32(p.add32(smem, kv_base), p.add32(p.shl32(phys[h], 5), p.add32(p.shl32(p.xor32(p.imm32(c), swz), 4), p.shl32(t, 1)))) for c in range(2)])

    gEvenBase = p.and32(g, 6)
    dOff = p.add32(p.shl32(t, 1), p.and32(g, 1))
    pGodd = p.setp("ne.u32", p.and32(g, 1), 0)
    vSel1 = p.selp32(pGodd, imm(p, "0x0051"), imm(p, "0x0040"))
    vPub = []
    for h in range(2):
        physEven = tiled_token_regs(p, p.add32(p.shl32(warp, 4), p.add32(gEvenBase, p.imm32(8 * h))))
        kp = key_pos(p, physEven)
        chunkSwz = p.xor32(p.shr32(kp, 4), t)
        vPub.append(p.add32(p.add32(smem, kv_base + 2048), p.add32(p.shl32(dOff, 6), p.add32(p.shl32(chunkSwz, 4), p.and32(kp, 15)))))

    kLane = p.add32(p.add32(smem, kv_base), bLaneOff)
    vSwz = p.and32(p.shr32(bNL, 1), 3)
    vLane = [p.add32(p.add32(smem, kv_base + 2048), p.add32(p.shl32(bNL, 6), p.shl32(p.xor32(p.xor32(bChunkL, p.imm32(2 * st)), vSwz), 4)))
             for st in range(2)]

    priorLane = p.add64(P["pPrior"], p.widen(p.add32(p.shl32(p.add32(p.shl32(warp, 4), g), 7), p.shl32(t, 2))))
    quarter2 = imm(p, "0x34003400")
    if post or upres:
        blendA = []; blendB = []
        for i in range(8):
            c = p.add32(p.shl32(ldPart, 4), p.imm32(2 * i))
            a = p.add64(auxBase, p.widen(p.shl32(p.add32(P["auxInputHalf"], c), 1)))
            r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{a}];"); blendA.append(r)
            if post:
                b = p.add64(auxBase, p.widen(p.shl32(p.add32(P["auxAdapterHalf"], c), 1)))
                r = p.reg("b32"); p.emit(f"ld.global.nc.b32 {r}, [{b}];"); blendB.append(r)
    priorRegs = []
    for m in range(8):
        c0 = p.reg("b32"); p.emit(f"ld.global.nc.b32 {c0}, [{priorLane}+{16 * m}];")
        c1 = p.reg("b32"); p.emit(f"ld.global.nc.b32 {c1}, [{priorLane}+{1024 + 16 * m}];")
        priorRegs.append([c0, c1])
    p.emit("bar.sync 0;")

    windowsXRcp = rcp_f32(p, P["windowsX"])
    def geometry(windowReg):
        wy, wx = fast_divmod(p, windowReg, P["windowsX"], windowsXRcp)
        gm = {}
        gm["windowX"] = p.sub32(p.shl32(wx, 3), P["shiftX"]); gm["windowY"] = p.sub32(p.shl32(wy, 3), P["shiftY"])
        gm["x"] = p.add32(gm["windowX"], ldTokX); gm["y"] = p.add32(gm["windowY"], ldTokY)
        pvx = p.setp("lt.u32", gm["x"], P["width"]); pvy = p.setp("lt.u32", gm["y"], P["height"])
        gm["valid"] = p.reg("pred"); p.emit(f"and.pred {gm['valid']}, {pvx}, {pvy};")
        gm["pixel"] = p.mad32(gm["y"], P["width"], gm["x"])
        if post or upres: gm["lowPixel"] = p.mad32(p.shr32(gm["y"], 1), P["lowWidth"], p.shr32(gm["x"], 1))
        gm["wy"] = wy
        return gm

    pWaitOn = p.setp("ne.u64", P["pWait"], 0)
    pSignalOn = p.setp("ne.u64", P["pSignal"], 0)
    def wait_window(gm, guard=None):
        skipW = p.label("NOWAIT_G")
        g2 = pWaitOn
        if guard is not None:
            g2 = p.reg("pred"); p.emit(f"and.pred {g2}, {pWaitOn}, {guard};")
        p.emit(f"@!{g2} bra.uni {skipW};")
        yTop = gm["windowY"]
        pNeg = p.setp("gt.s32", p.imm32(0), yTop)
        y0 = p.selp32(pNeg, p.imm32(0), yTop)
        y1 = p.add32(yTop, 7)
        hm1 = p.sub32(P["height"], 1)
        y1 = p.selp32(p.setp("gt.u32", y1, hm1), hm1, y1)
        pS1 = p.setp("eq.u32", P["waitScale"], 1); pS2 = p.setp("eq.u32", P["waitScale"], 2)
        y0 = p.selp32(pS1, p.shl32(y0, 1), p.selp32(pS2, p.shr32(y0, 1), y0))
        y1 = p.selp32(pS1, p.add32(p.shl32(y1, 1), p.imm32(1)), p.selp32(pS2, p.shr32(y1, 1), y1))
        wr0 = p.shr32(p.add32(y0, P["waitShiftY"]), 3); wr1 = p.shr32(p.add32(y1, P["waitShiftY"]), 3)
        sync_wait(p, P["pWait"], wr0, wr1, P["waitExpected"], lane, None, warp, error64=P["pError"])
        p.emit(f"{skipW}:")

    def issue_cp_pair(gmA, predA, gmB, predB):
        """Stream a pair of windows directly into prefWarpA/B using cp.async.cg.L2::256B (zero-filled OOB)."""
        offA = p.selp32(predA, p.add32(p.shl32(gmA["pixel"], 5), p.shl32(ldPart, 4)), p.imm32(0))
        szA = p.selp32(predA, p.imm32(16), p.imm32(0))
        offB = p.selp32(predB, p.add32(p.shl32(gmB["pixel"], 5), p.shl32(ldPart, 4)), p.imm32(0))
        szB = p.selp32(predB, p.imm32(16), p.imm32(0))
        p.emit(f"cp.async.cg.shared.global.L2::256B [{prefDstA}], [{p.add64(P['pState'], p.widen(offA))}], 16, {szA};")
        p.emit(f"cp.async.cg.shared.global.L2::256B [{prefDstB}], [{p.add64(P['pState'], p.widen(offB))}], 16, {szB};")
        p.emit("cp.async.commit_group;")

    def load_v4(base, byteOff, pred, produced):
        r = p.regs("b32", 4)
        for q in r: p.emit(f"mov.b32 {q}, 0;")
        addr = p.add64(base, p.widen(byteOff))
        hint = "cg" if produced else "nc"
        p.emit(f"@{pred} ld.global.{hint}.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}];")
        return r

    def issue_loads_reg(gm, pred):
        pixel = gm["pixel"]
        regs = load_v4(P["pState"], p.add32(p.shl32(pixel, 5), p.shl32(ldPart, 4)), pred, False)
        if post:
            regs += load_v4(P["pLow"], p.add32(p.shl32(gm["lowPixel"], 5), p.shl32(ldPart, 4)), pred, True)
        elif upres:
            regs += load_v4(P["pLow"], p.add32(p.shl32(gm["lowPixel"], 6), p.shl32(ldPart, 5)), pred, False)
            regs += load_v4(P["pLow"], p.add32(p.add32(p.shl32(gm["lowPixel"], 6), p.shl32(ldPart, 5)), p.imm32(16)), pred, False)
        return regs

    def st_v4(addr, r): p.emit(f"st.shared.v4.b32 [{addr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
    def warp_sync(): p.emit("bar.warp.sync 0xffffffff;")
    def e4_word_pairs(words):
        out = []
        for w in words:
            lo = p.reg("b16"); hi = p.reg("b16")
            p.emit(f"mov.b32 {{{lo}, {hi}}}, {w};")
            out += [lo, hi]
        return out

    stride2 = p.shl32(nctaid, 1)
    window = p.reg("b32"); p.emit(f"mov.u32 {window}, {ctaid};")
    pW = p.setp("lt.u32", window, P["windowCount"])
    endL = p.label("END"); loopL = p.label("WINDOW")
    p.emit(f"@!{pW} bra {endL};")

    # Carry geometry of current window pair across loop iterations
    def alloc_gm_carry():
        return {"windowX": p.reg("b32"), "windowY": p.reg("b32"), "pixel": p.reg("b32"),
                "wy": p.reg("b32"), "valid": p.reg("pred"),
                "lowPixel": p.reg("b32") if (post or upres) else None}

    tmpP = p.reg("b32")
    def assign_gm(dst, src):
        for k in ("windowX", "windowY", "pixel", "wy"):
            p.emit(f"mov.u32 {dst[k]}, {src[k]};")
        if dst["lowPixel"] is not None:
            p.emit(f"mov.u32 {dst['lowPixel']}, {src['lowPixel']};")
        p.emit(f"selp.b32 {tmpP}, 1, 0, {src['valid']}; setp.ne.u32 {dst['valid']}, {tmpP}, 0;")

    gmA0 = geometry(window)
    winB0 = p.add32(window, nctaid)
    pHasB0 = p.setp("lt.u32", winB0, P["windowCount"])
    gmB0 = geometry(winB0)
    wait_window(gmA0)
    wait_window(gmB0, pHasB0)
    pLoadB0 = p.reg("pred"); p.emit(f"and.pred {pLoadB0}, {gmB0['valid']}, {pHasB0};")

    cGmA = alloc_gm_carry(); cGmB = alloc_gm_carry()
    assign_gm(cGmA, gmA0); assign_gm(cGmB, gmB0)
    cHasB = p.reg("pred"); p.emit(f"selp.b32 {tmpP}, 1, 0, {pHasB0}; setp.ne.u32 {cHasB}, {tmpP}, 0;")

    if use_cp_prefetch:
        issue_cp_pair(gmA0, gmA0["valid"], gmB0, pLoadB0)
    else:
        firstA = issue_loads_reg(gmA0, gmA0["valid"])
        firstB = issue_loads_reg(gmB0, pLoadB0)
        inA_carry = p.regs("b32", len(firstA))
        inB_carry = p.regs("b32", len(firstB))
        for dst, src in zip(inA_carry, firstA): p.emit(f"mov.b32 {dst}, {src};")
        for dst, src in zip(inB_carry, firstB): p.emit(f"mov.b32 {dst}, {src};")

    p.emit(f"{loopL}:")
    gmA, gmB, pHasB = cGmA, cGmB, cHasB
    nextWindow = p.add32(window, stride2)
    pNext = p.setp("lt.u32", nextWindow, P["windowCount"])

    # ---- Phase F inputs for BOTH windows
    if use_cp_prefetch:
        p.emit("cp.async.wait_group 0;")
        warp_sync()
        if pre:
            faA = ldm4(p, prefAA)
            faB = ldm4(p, prefAB)
            # prefWarpA/B is already read by this warp -> wait for CTA bar or prefetch AFTER warp_sync?
            # Each warp owns its OWN prefWarpA/B slice! So after warp_sync(), prefWarpA/B is 100% FREE for next pair!
            warp_sync()
            adA = []; adB = []
            for i2 in range(2):
                r = ldm4(p, p.add32(wf16B, i2 * 512))
                for jj in range(2):
                    b = (r[0], r[1]) if jj == 0 else (r[2], r[3])
                    dA = zero_tile(p); mma_f16(p, dA, faA, b, dA); adA.append(dA)
                    dB = zero_tile(p); mma_f16(p, dB, faB, b, dB); adB.append(dB)
            ffnA = [[hmul2(p, adA[j][h], auxFfn[j]) for h in range(2)] for j in range(4)]
            ffnB = [[hmul2(p, adB[j][h], auxFfn[j]) for h in range(2)] for j in range(4)]
            xaA = pack_c_to_a(p, adA, zero)
            xaB = pack_c_to_a(p, adB, zero)
        else:
            xaA = ldm4(p, prefAA)
            xaB = ldm4(p, prefAB)
            ffnA = [[None, None] for _ in range(4)]
            ffnB = [[None, None] for _ in range(4)]
            for j in range(4):
                for h in range(2):
                    hcA = p.reg("b16"); p.emit(f"ld.shared.b16 {hcA}, [{cBaseA[j >> 1]}+{2 * (j & 1) + 256 * h}];")
                    ffnA[j][h] = hmul2(p, e4x2_to_f16x2(p, hcA), auxFfn[j])
                    hcB = p.reg("b16"); p.emit(f"ld.shared.b16 {hcB}, [{cBaseB[j >> 1]}+{2 * (j & 1) + 256 * h}];")
                    ffnB[j][h] = hmul2(p, e4x2_to_f16x2(p, hcB), auxFfn[j])
            warp_sync()
        # Immediately issue async prefetch of the NEXT window pair into prefWarpA/B (overlaps ALL of FFN+QKV+Attn+Proj!)
        gmNA = geometry(nextWindow)
        nextWinB = p.add32(nextWindow, nctaid)
        pNextB = p.setp("lt.u32", nextWinB, P["windowCount"])
        gmNB = geometry(nextWinB)
        wait_window(gmNA, pNext)
        wait_window(gmNB, pNextB)
        pLoadNA = p.reg("pred"); p.emit(f"and.pred {pLoadNA}, {gmNA['valid']}, {pNext};")
        pLoadNB = p.reg("pred"); p.emit(f"and.pred {pLoadNB}, {gmNB['valid']}, {pNextB};")
        issue_cp_pair(gmNA, pLoadNA, gmNB, pLoadNB)
    else:
        def prep_post_upres(inp):
            cInit = [[None, None] for _ in range(4)]
            xw = inp[0:4]
            if post: sk = inp[4:8]
            else: sk0, sk1 = inp[4:8], inp[8:12]
            adPairs = e4_word_pairs(xw)
            if post: upPairs = e4_word_pairs(sk)
            raw = []
            for i in range(8):
                ad = nanzero(p, e4x2_to_f16x2(p, adPairs[i]), zero)
                if post:
                    up = nanzero(p, e4x2_to_f16x2(p, upPairs[i]), zero)
                    raw.append(hfma2(p, ad, blendB[i], hmul2(p, up, blendA[i])))
                else:
                    raw.append(hfma2(p, ad, blendA[i], (sk0 + sk1)[i]))
            st_v4(stgLdF16, raw[0:4]); st_v4(p.add32(stgLdF16, 16), raw[4:8])
            warp_sync()
            for j in range(4):
                for h in range(2):
                    r = p.reg("b32")
                    p.emit(f"ld.shared.b32 {r}, [{cBaseF16Perm}+{32 * (j >> 1) + 4 * (j & 1) + 640 * h}];")
                    cInit[j][h] = r
            warp_sync()
            codes = [cvt_e4x2(p, nanzero(p, raw[i], zero)) for i in range(8)]
            cw = [pack16(p, codes[2 * i], codes[2 * i + 1]) for i in range(4)]
            st_v4(stgLdE4, cw)
            warp_sync()
            xa = ldm4(p, stgA)
            warp_sync()
            return xa, [[hmul2(p, cInit[j][h], auxFfn[j]) for h in range(2)] for j in range(4)]
        xaA, ffnA = prep_post_upres(inA_carry)
        xaB, ffnB = prep_post_upres(inB_carry)
        p.emit("bar.sync 0;")   # all warps finished stgWarp before any warp writes kv_base (aliased)

    # ---- FFN for BOTH windows: share W1 & W2 ldmatrix across winA and winB!
    for qq in range(4):
        hidA = []; hidB = []
        for i2 in range(2):
            r = ldm4(p, p.add32(w1B, (2 * qq + i2) * 512))
            for jj in range(2):
                b = (r[0], r[1]) if jj == 0 else (r[2], r[3])
                dA = zero_tile(p); mma_e4(p, dA, xaA, b, dA); hidA.append(dA)
                dB = zero_tile(p); mma_e4(p, dB, xaB, b, dB); hidB.append(dB)
        def pack_hid(hid):
            q = []
            for d in hid:
                s0 = silu(p, d[0], silu_k); s1 = silu(p, d[1], silu_k)
                q.append([b16_to_b32(p, cvt_e4x2(p, s0)), b16_to_b32(p, cvt_e4x2(p, s1))])
            return [prmt(p, q[0][0], q[1][0], "0x5410"), prmt(p, q[0][1], q[1][1], "0x5410"),
                    prmt(p, q[2][0], q[3][0], "0x5410"), prmt(p, q[2][1], q[3][1], "0x5410")]
        a2A = pack_hid(hidA)
        a2B = pack_hid(hidB)
        for i2 in range(2):
            r = ldm4(p, p.add32(w2B, qq * 1024 + i2 * 512))
            for jj in range(2):
                j = 2 * i2 + jj
                b = (r[0], r[1]) if jj == 0 else (r[2], r[3])
                mma_e4(p, ffnA[j], a2A, b, ffnA[j])
                mma_e4(p, ffnB[j], a2B, b, ffnB[j])

    # Zero-shuffle ffn -> ffnQ!
    ffnQA = pack_c_to_a(p, ffnA)
    ffnQB = pack_c_to_a(p, ffnB)

    # ---- Sequential QKV for BOTH windows: share Wqkv ldmatrix!
    def qkv_both(m):
        accA = []; accB = []
        for i2 in range(2):
            r = ldm4(p, p.add32(wqkvB, (2 * m + i2) * 512))
            for jj in range(2):
                b = (r[0], r[1]) if jj == 0 else (r[2], r[3])
                dA = zero_tile(p); mma_e4(p, dA, ffnQA, b, dA); accA.append(dA)
                dB = zero_tile(p); mma_e4(p, dB, ffnQB, b, dB); accB.append(dB)
        return accA, accB

    def store_k(kn, slotOff):
        for h in range(2):
            for j in range(4):
                hc = cvt_e4x2(p, kn[j][h])
                p.emit(f"st.shared.b16 [{kPub[h][j >> 1]}+{slotOff + 8 * (j & 1)}], {hc};")

    def store_v_permuted(vtiles, slotOff):
        for h in range(2):
            for j in range(4):
                vc = cvt_e4x2(p, vtiles[j][h])
                w0 = b16_to_b32(p, vc)
                w1 = shfl_xor(p, w0, 4)
                a = p.selp32(pGodd, w1, w0); b = p.selp32(pGodd, w0, w1)
                p16 = prmt(p, a, b, vSel1)
                h16 = b32_to_b16(p, p16)
                p.emit(f"st.shared.b16 [{vPub[h]}+{slotOff + 512 * j}], {h16};")

    kA, kB = qkv_both(1)
    store_k(normalize(p, kA, li, zero), 0)
    store_k(normalize(p, kB, li, zero), 4096)

    vA, vB = qkv_both(2)
    store_v_permuted(vA, 0)
    store_v_permuted(vB, 4096)

    qA, qB = qkv_both(0)
    mqA = acc_to_a(p, normalize(p, qA, li, zero, scale2), li)
    mqB = acc_to_a(p, normalize(p, qB, li, zero, scale2), li)

    p.emit("bar.sync 0;")   # BOTH windows' K and V are visible!

    # ---- Attention: winA then winB (interleaved Q*K^T / exp_weight + zero-shuffle P*V + zero-shuffle o->attended!)
    def attend_one(mq, slotOff):
        e = [[None, None] for _ in range(8)]
        for m2 in range(4):
            s0 = [p.reg("b32"), p.reg("b32")]; s1 = [p.reg("b32"), p.reg("b32")]
            p.emit(f"mov.b32 {s0[0]}, {priorRegs[2 * m2][0]}; mov.b32 {s0[1]}, {priorRegs[2 * m2][1]};")
            p.emit(f"mov.b32 {s1[0]}, {priorRegs[2 * m2 + 1][0]}; mov.b32 {s1[1]}, {priorRegs[2 * m2 + 1][1]};")
            r = ldm4(p, p.add32(kLane, slotOff + m2 * 512))
            mma_e4(p, s0, mq, (r[0], r[1]), s0)
            mma_e4(p, s1, mq, (r[2], r[3]), s1)
            if m2 > 0:
                pm = m2 - 1
                e[2 * pm][0] = exp_weight(p, prev_s0[0], exp_k); e[2 * pm][1] = exp_weight(p, prev_s0[1], exp_k)
                e[2 * pm + 1][0] = exp_weight(p, prev_s1[0], exp_k); e[2 * pm + 1][1] = exp_weight(p, prev_s1[1], exp_k)
            prev_s0, prev_s1 = s0, s1
        e[6][0] = exp_weight(p, prev_s0[0], exp_k); e[6][1] = exp_weight(p, prev_s0[1], exp_k)
        e[7][0] = exp_weight(p, prev_s1[0], exp_k); e[7][1] = exp_weight(p, prev_s1[1], exp_k)

        rec2 = [None, None]
        for h in range(2):
            bp = [hadd2(p, e[2 * j][h], e[2 * j + 1][h]) for j in range(4)]
            tp = hadd2(p, hadd2(p, hadd2(p, bp[0], bp[1]), bp[2]), bp[3])
            tq = [shfl_idx(p, tp, src) for src in li.quadLanes]
            parts = [unpack16(p, x) for x in tq]
            even = hadd(p, hadd(p, hadd(p, parts[0][0], parts[1][0]), parts[2][0]), parts[3][0])
            odd = hadd(p, hadd(p, hadd(p, parts[0][1], parts[1][1]), parts[2][1]), parts[3][1])
            total = hadd(p, even, odd)
            f = p.reg("f32"); p.emit(f"cvt.f32.f16 {f}, {total};")
            rc = p.reg("f32"); p.emit(f"rcp.rn.f32 {rc}, {f};")
            rec = p.reg("f16"); p.emit(f"cvt.rn.f16.f32 {rec}, {rc};")
            rec2[h] = pack16(p, rec, rec)

        o = [zero_tile(p) for _ in range(4)]
        for kb in range(2):
            c = [[cvt_e4x2(p, hmul2(p, e[4 * kb + j][h], rec2[h])) for h in range(2)] for j in range(4)]
            pa = [pack16(p, c[0][0], c[1][0]), pack16(p, c[0][1], c[1][1]),
                  pack16(p, c[2][0], c[3][0]), pack16(p, c[2][1], c[3][1])]
            for d2 in range(2):
                r = ldm4(p, p.add32(vLane[kb], slotOff + d2 * 1024))
                mma_e4(p, o[2 * d2], pa, (r[0], r[1]), o[2 * d2])
                mma_e4(p, o[2 * d2 + 1], pa, (r[2], r[3]), o[2 * d2 + 1])
        return pack_c_to_a(p, o)

    attA = attend_one(mqA, 0)
    attB = attend_one(mqB, 4096)

    # For post/upres, issue next-pair register loads here (overlaps with Wproj + output stores!)
    if not use_cp_prefetch:
        gmNA = geometry(nextWindow)
        nextWinB = p.add32(nextWindow, nctaid)
        pNextB = p.setp("lt.u32", nextWinB, P["windowCount"])
        gmNB = geometry(nextWinB)
        wait_window(gmNA, pNext)
        wait_window(gmNB, pNextB)
        pLoadNA = p.reg("pred"); p.emit(f"and.pred {pLoadNA}, {gmNA['valid']}, {pNext};")
        pLoadNB = p.reg("pred"); p.emit(f"and.pred {pLoadNB}, {gmNB['valid']}, {pNextB};")
        nxtA = issue_loads_reg(gmNA, pLoadNA)
        nxtB = issue_loads_reg(gmNB, pLoadNB)

    # ---- Projection for BOTH windows: share Wproj ldmatrix!
    resA = [[hmul2(p, ffnA[j][h], auxAttn[j]) for h in range(2)] for j in range(4)]
    resB = [[hmul2(p, ffnB[j][h], auxAttn[j]) for h in range(2)] for j in range(4)]
    for i2 in range(2):
        r = ldm4(p, p.add32(wprojB, i2 * 512))
        for jj in range(2):
            j = 2 * i2 + jj
            b = (r[0], r[1]) if jj == 0 else (r[2], r[3])
            mma_e4(p, resA[j], attA, b, resA[j])
            mma_e4(p, resB[j], attB, b, resB[j])

    # ---- Outputs (un-permute perm32 into natural channel order in stgWarp / poolStg!)
    stgOutPerm = p.add32(stgWarp, p.add32(p.shl32(g, 5), p.shl32(t, 2)))
    stgRead = p.add32(stgWarp, p.add32(p.shl32(ldRow, 5), p.shl32(ldPart, 4)))

    def emit_outputs(res, gm, guard):
        valid = gm["valid"]
        if guard is not None:
            v2 = p.reg("pred"); p.emit(f"and.pred {v2}, {valid}, {guard};"); valid = v2
        if outE4:
            for j in range(4):
                for h in range(2):
                    hc = cvt_e4x2(p, res[j][h])
                    p.emit(f"st.shared.b16 [{stgOutPerm}+{16 * (j >> 1) + 2 * (j & 1) + 256 * h}], {hc};")
            warp_sync()
            r = p.regs("b32", 4)
            p.emit(f"ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{stgRead}];")
            addr = p.add64(P["pOutE4"], p.widen(p.add32(p.shl32(gm["pixel"], 5), p.shl32(ldPart, 4))))
            p.emit(f"@{valid} st.global.v4.b32 [{addr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
            warp_sync()
        if pool:
            poolStg = p.add32(stgWarp, 512)
            gEven = p.setp("eq.u32", p.and32(g, 1), 0)
            poolDst = p.add32(poolStg, p.add32(p.shl32(p.shr32(g, 1), 5), p.shl32(t, 2)))
            for j in range(4):
                a, c = res[j][0], res[j][1]
                b = shfl_xor(p, a, 4); d = shfl_xor(p, c, 4)
                v = hmul2(p, hadd2(p, hadd2(p, a, b), hadd2(p, c, d)), quarter2)
                hc = cvt_e4x2(p, v)
                p.emit(f"@{gEven} st.shared.b16 [{poolDst}+{16 * (j >> 1) + 2 * (j & 1)}], {hc};")
            warp_sync()
            pLane8 = p.setp("lt.u32", lane, 8)
            i = p.shr32(lane, 1); part = p.and32(lane, 1)
            r = p.regs("b32", 4)
            raddr = p.add32(poolStg, p.add32(p.shl32(i, 5), p.shl32(part, 4)))
            p.emit(f"@{pLane8} ld.shared.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{raddr}];")
            sx = p.add32(gm["windowX"], p.shl32(i, 1)); sy = p.add32(gm["windowY"], p.shl32(warp, 1))
            sx1 = p.add32(sx, 1); sy1 = p.add32(sy, 1)
            pvx = p.setp("lt.u32", sx1, P["width"]); pvy = p.setp("lt.u32", sy1, P["height"])
            pv = p.reg("pred"); p.emit(f"and.pred {pv}, {pvx}, {pvy}; and.pred {pv}, {pv}, {pLane8};")
            pnx = p.setp("ge.s32", sx, 0); pny = p.setp("ge.s32", sy, 0)
            p.emit(f"and.pred {pv}, {pv}, {pnx}; and.pred {pv}, {pv}, {pny};")
            if guard is not None: p.emit(f"and.pred {pv}, {pv}, {guard};")
            low = p.mad32(p.shr32(sy, 1), P["lowWidth"], p.shr32(sx, 1))
            addr = p.add64(P["pOut2"], p.widen(p.add32(p.shl32(low, 5), p.shl32(part, 4))))
            p.emit(f"@{pv} st.global.v4.b32 [{addr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")
            warp_sync()

    p.emit("bar.sync 0;")   # all warps finished reading kv_base before stgWarp (aliased) is written
    emit_outputs(resA, gmA, None)
    emit_outputs(resB, gmB, pHasB)

    if head:
        hdA = zero_tile(p); hdB = zero_tile(p)
        hLane = p.add32(p.add32(smem, WF16S), p.add32(p.shl32(l8, 6), p.shl32(p.and32(lm, 1), 4)))
        for step in range(2):
            b = ldm2(p, p.add32(hLane, step * 32))
            mma_f16(p, hdA, acc_f16_to_a(resA, step), b, hdA)
            mma_f16(p, hdB, acc_f16_to_a(resB, step), b, hdB)
        pT2 = p.setp("lt.u32", t, 2)
        for hd, gm, guard in ((hdA, gmA, None), (hdB, gmB, pHasB)):
            for h in range(2):
                xo = p.add32(gm["windowX"], g); yo = p.add32(gm["windowY"], p.add32(p.shl32(warp, 1), p.imm32(h)))
                pvx = p.setp("lt.u32", xo, P["width"]); pvy = p.setp("lt.u32", yo, P["height"])
                pv = p.reg("pred"); p.emit(f"and.pred {pv}, {pvx}, {pvy}; and.pred {pv}, {pv}, {pT2};")
                if guard is not None: p.emit(f"and.pred {pv}, {pv}, {guard};")
                lo, hi = unpack16(p, hd[h])
                f0 = p.reg("f32"); p.emit(f"cvt.f32.f16 {f0}, {lo};")
                f1 = p.reg("f32"); p.emit(f"cvt.f32.f16 {f1}, {hi};")
                px = p.mad32(yo, P["width"], xo)
                addr = p.add64(P["pOut2"], p.widen(p.add32(p.shl32(px, 4), p.shl32(t, 3))))
                p.emit(f"@{pv} st.global.v2.f32 [{addr}], {{{f0}, {f1}}};")

    skipSig = p.label("NOSIG")
    p.emit(f"@!{pSignalOn} bra.uni {skipSig};")
    p.emit("fence.acq_rel.gpu;")
    p.emit("bar.sync 0;")
    pSigA = p.setp("eq.u32", tid, 0)
    sigAddrA = p.add64(P["pSignal"], p.widen(p.shl32(gmA["wy"], 2)))
    p.emit(f"@{pSigA} red.release.gpu.global.add.u32 [{sigAddrA}], 1;")
    pSigB = p.reg("pred"); p.emit(f"and.pred {pSigB}, {pSigA}, {pHasB};")
    sigAddrB = p.add64(P["pSignal"], p.widen(p.shl32(gmB["wy"], 2)))
    p.emit(f"@{pSigB} red.release.gpu.global.add.u32 [{sigAddrB}], 1;")
    p.emit(f"{skipSig}:")

    if not use_cp_prefetch:
        for dst, src in zip(inA_carry, nxtA): p.emit(f"mov.b32 {dst}, {src};")
        for dst, src in zip(inB_carry, nxtB): p.emit(f"mov.b32 {dst}, {src};")
    assign_gm(cGmA, gmNA); assign_gm(cGmB, gmNB)
    p.emit(f"selp.b32 {tmpP}, 1, 0, {pNextB}; setp.ne.u32 {cHasB}, {tmpP}, 0;")
    p.emit(f"mov.u32 {window}, {nextWindow};")
    p.emit(f"@{pNext} bra {loopL};")
    p.emit(f"{endL}:")
    p.emit("ret;")
    return name, p.finish()


if __name__ == "__main__":
    flags, out = int(sys.argv[1]), sys.argv[2]
    max_regs = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) else None
    name, text = generate(flags, max_regs)
    open(out, "w").write(text)
    print(name)
