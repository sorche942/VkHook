#!/usr/bin/env python3
"""Build exactly the upstream scripts/build_shaders.ps1 PTX variants on any host."""
import argparse
from pathlib import Path
import subprocess
import sys


def variants():
    result = {}

    def add(name, generator, before, after=()):
        result[name + '.ptx'] = (generator + '.py', tuple(map(str, before)), tuple(map(str, after)))

    for k in (64, 128, 256):
        add(f'mlp_e4m3_K{k}', 'mlp_e4m3', (k,), (3, 1, 1))
    add('mlp_e4m3_K64_M2_H256_N64_nb', 'mlp_e4m3', (64,), (2, 1, 2, 128, 256, 64, 0))
    add('downsample2x_e4m3', 'ops_e4m3', ('downsample2x',))
    add('upsample_residual_e4m3', 'ops_e4m3', ('upsample_residual',))
    for k, bn in ((64, 64), (128, 128), (256, 128), (512, 128)):
        add(f'gemm_pool_e4m3_K{k}_n{bn}', 'gemm_pool_e4m3', (k, bn))
    for c in (64, 128, 256, 512):
        add(f'qkv_e4m3_K{c}', 'qkv_e4m3', (c,), (128,))   # 2-win/CTA: 4 CTAs/SM at .maxnreg 128 with zero spills
    for k in (32, 64, 128, 256, 512, 1024):
        for flags in (5, 13, 4, 8, 6):
            add(f'gemm2_e4m3_K{k}_f{flags}', 'gemm2_e4m3', (k, flags))
    add('gemm2_e4m3_K64_f8_n32', 'gemm2_e4m3', (64, 8), (0, 3, 32))
    # MT=2 expert FFN: 4/8/16 warps for C=64/128/256 (R=4 -> 64 rows/CTA), .maxnreg 128 gives 4/2/1 CTAs/SM with zero spills.
    for c, rows, regs in ((64, 4, 128), (128, 4, 128), (256, 4, 128)):
        add(f'ffn_e4m3_C{c}_R{rows}', 'ffn_e4m3', (c, rows), (regs,))
        add(f'ffn_e4m3_C{c}_R{rows}_proj', 'ffn_e4m3', (c, rows), (regs, 1))
    for k, flags, steps, splits in ((4096, 1, 32, 4), (1024, 0, 16, 2), (1024, 1, 8, 4), (1024, 0, 8, 4)):
        add(f'gemmt_e4m3_K{k}_f{flags}_p{steps}_s{splits}', 'gemmt_e4m3', (k, flags, steps, splits))
    for splits, flags in ((4, 4), (2, 8), (4, 8)):
        add(f'reduce_e4m3_s{splits}_f{flags}', 'reduce_e4m3', (splits, flags))
    for k, flags, splits in ((1024, 6, 1), (4096, 5, 4), (1024, 8, 2), (1024, 5, 4)):
        name = f'gemmv_e4m3_K{k}_f{flags}_s{splits}'
        add(name, 'gemmv_e4m3', (k, flags, splits))
        add(name + '_m96', 'gemmv_e4m3', (k, flags, splits), (4, 6, 0, 0, 0, 96))
    for padded in (64, 128, 192, 256):
        add(f'global_attention_e4m3_p{padded}', 'global_attention_e4m3', (padded,))
    add('global_normalize_e4m3', 'global_attention_stream_e4m3', ('normalize',))
    add('global_attention_stream_e4m3', 'global_attention_stream_e4m3', ('attention',), (4,))
    add('vit_qkv_norm_e4m3_K1024_p16', 'vit_qkv_norm_e4m3', (1024, 16))
    for k, flags in ((512, 4), (512, 5), (512, 13), (256, 5), (4096, 5), (1024, 8), (1024, 5)):
        add(f'gemmv_e4m3_K{k}_f{flags}_s1_m96', 'gemmv_e4m3', (k, flags, 1), (4, 6, 0, 0, 0, 96))
    # High-throughput 32 KB SMEM Blackwell/Ada GEMM (in-CTA partition accumulation, zero split-K).
    for k, flags, part, bm in (
        # ViT expand, contract, proj, fallback QKV, decoder transition (128x128 for >=1024 rows, 64x128 for 384..1023)
        (1024, 6, 0, 128), (1024, 6, 0, 64),
        (4096, 5, 32, 128), (4096, 5, 32, 64),
        (1024, 5, 8, 128), (1024, 5, 8, 64),
        (1024, 8, 16, 128), (1024, 8, 16, 64),
        (1024, 8, 8, 64), (1024, 8, 8, 128),
        # split512, c256, c128, transitions (unpartitioned, N % 128 == 0)
        (512, 4, 0, 128), (512, 4, 0, 64),
        (512, 5, 0, 128), (512, 5, 0, 64),
        (512, 8, 0, 128), (512, 8, 0, 64),
        (512, 13, 0, 128), (512, 13, 0, 64),
        (256, 4, 0, 128), (256, 5, 0, 128), (256, 8, 0, 128), (256, 13, 0, 128),
        (128, 4, 0, 128), (128, 5, 0, 128), (128, 13, 0, 128),
        (64, 4, 0, 128),
    ):
        add(f'gemmf_e4m3_K{k}_f{flags}_p{part}_m{bm}', 'gemmf_e4m3', (k, flags, part, bm))
    for flags in (2, 66, 74, 130, 48):
        add(f'block32_e4m3_f{flags}', 'block32_e4m3', (flags,), (128,) if flags in (48, 130) else ())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--generate', choices=variants())
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.list:
        print('\n'.join(variants()))
        return
    if args.generate is None or args.output is None:
        parser.error('--generate and --output are required unless --list is used')
    generator, before, after = variants()[args.generate]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-B', str(Path(__file__).parent / 'ptx' / generator),
                    *before, str(args.output), *after], check=True)


if __name__ == '__main__':
    main()
