"""Benchmark Hopper (SM90) LATTICE 2D HiBNM GEMM vs cuBLAS & SlideSparse on LLM FFN shapes."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/moe_batch"))

import deep_gemm

from sparse_gemm.hybrid_sparse import (
    HybridBlockSparseLayout,
    HybridBlockSparseWeight,
    dense_to_hybrid_block_sparse,
    hybrid_block_sparse_grouped_contiguous_wgmma_tma,
    hybrid_block_sparse_grouped_masked_wgmma_tma,
)

HAS_SLIDESPARSE = False
try:
    from moe_batch_baselines import (
        SlideSparseBatch,
        prune_2_of_8,
        slide_activation_2_of_8,
        slide_weight_2_of_8,
    )
    HAS_SLIDESPARSE = True
except Exception as e:
    print(f"[warn] SlideSparse import failed: {e}", flush=True)


@dataclass(frozen=True)
class DenseModelSpec:
    hidden: int
    intermediate: int


DENSE_MODEL_SPECS = {
    "qwen3_8b": DenseModelSpec(4096, 12288),
    "llama31_8b": DenseModelSpec(4096, 14336),
    "qwen25_14b": DenseModelSpec(5120, 13824),
    "llama31_70b": DenseModelSpec(8192, 28672),
}

DEFAULT_MODELS = ["qwen3_8b", "llama31_8b", "qwen25_14b", "llama31_70b"]

PROJECTIONS = {
    "gate_up": lambda spec: (2 * spec.intermediate, spec.hidden),
    "down": lambda spec: (spec.hidden, spec.intermediate),
}


def make_hybrid_mask_2d(weight: torch.Tensor, layout: HybridBlockSparseLayout) -> torch.Tensor:
    mask = torch.zeros_like(weight, dtype=torch.bool)
    block_rows = weight.shape[0] // layout.block_h
    block_cols = weight.shape[1] // layout.block_w
    for r in range(block_rows):
        rs = r * layout.block_h
        for g in range(0, block_cols, layout.block_m):
            for lb in range(layout.block_n):
                cs = (g + lb) * layout.block_w
                blk = mask[rs : rs + layout.block_h, cs : cs + layout.block_w].reshape(layout.block_h, -1, 4)
                blk[..., 2:] = True
    return mask


def as_single_expert(packed: HybridBlockSparseWeight) -> HybridBlockSparseWeight:
    n, k = packed.original_shape
    return HybridBlockSparseWeight(
        original_shape=(1, n, k),
        layout=packed.layout,
        block_selector=packed.block_selector.unsqueeze(0),
        dense_values=packed.dense_values.unsqueeze(0),
        sparse_values=packed.sparse_values.unsqueeze(0),
        sparse_metadata=packed.sparse_metadata.unsqueeze(0),
        hardware_metadata=packed.hardware_metadata.unsqueeze(0),
    )


def time_cuda(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def run_benchmark(args: argparse.Namespace) -> None:
    fields = [
        "model", "projection", "backend", "M", "N", "K",
        "dtype", "config", "latency_us", "effective_tflops",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu_name} (SM{cc[0]}{cc[1]}), HAS_SLIDESPARSE={HAS_SLIDESPARSE}", flush=True)

    all_speedups = []

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for model in args.models:
            spec = DENSE_MODEL_SPECS[model]
            for proj in args.projections:
                n, k = PROJECTIONS[proj](spec)
                print(f"\n=== {model} {proj}: N={n}, K={k} ===", flush=True)

                torch.manual_seed(args.seed)
                layout = HybridBlockSparseLayout(64, 64, 1, 2)
                src = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
                packed = dense_to_hybrid_block_sparse(src, make_hybrid_mask_2d(src, layout), layout)
                packed_e1 = as_single_expert(packed)
                del src
                dense_w = packed.to_dense().contiguous()
                wt = dense_w.t().contiguous()
                w_slide = None
                if HAS_SLIDESPARSE and not args.skip_slidesparse:
                    try:
                        w_2of8 = prune_2_of_8(dense_w).contiguous()
                        w_slide = slide_weight_2_of_8(w_2of8).unsqueeze(0).contiguous()
                        del w_2of8
                    except Exception as e:
                        print(f"  [warn] SlideSparse weight prep failed: {e}", flush=True)
                torch.cuda.empty_cache()

                for m in args.m_values:
                    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
                    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
                    ref = torch.mm(a, wt)
                    flops = 2 * m * n * k

                    # 1. cuBLAS (torch.mm)
                    mm_us = time_cuda(lambda: torch.mm(a, wt, out=out), args.warmup, args.iterations)

                    best_us = 1e18
                    best_cfg = ""

                    # 2. Dedicated SM90 Stream-K 2D kernel for small/mid M (16, 32, 64)
                    if m in (16, 32, 64):
                        out_sk = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
                        sk_cfgs = (
                            [(16, 3, 4, 0), (16, 4, 3, 0)] if m == 16 else
                            ([(32, 3, 3, 0), (32, 4, 2, 0)] if m == 32 else
                             [(64, 3, 2, 0), (64, 3, 2, 1)])
                        )
                        for tm, ns, mb, wc in sk_cfgs:
                            def sk_fn(tm=tm, ns=ns, mb=mb, wc=wc):
                                deep_gemm._C.hybrid_block_sparse_bf16_gemm_hopper_splitk(
                                    a, packed.block_selector, packed.dense_values,
                                    packed.sparse_values, packed.hardware_metadata,
                                    out_sk, tm, ns, mb, wc,
                                )
                            sk_fn()
                            torch.cuda.synchronize()
                            torch.testing.assert_close(out_sk, ref, rtol=2e-2, atol=2e-2)
                            us = time_cuda(sk_fn, args.warmup, args.iterations)
                            if us < best_us:
                                best_us = us
                                best_cfg = f"sm90_streamk_tm{tm}_s{ns}_mb{mb}_w{wc}"
                        del out_sk

                    # 3. Hopper SM90 contiguous path (output128x64 persistent) for m >= 128
                    if m >= 128 and m % 128 == 0:
                        glayout = torch.tensor([m], dtype=torch.int32, device="cuda")
                        out_c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                        try:
                            def contig_fn():
                                return hybrid_block_sparse_grouped_contiguous_wgmma_tma(
                                    a, packed_e1, glayout, 128, out=out_c
                                )
                            contig_fn()
                            torch.cuda.synchronize()
                            torch.testing.assert_close(out_c, ref, rtol=2e-2, atol=2e-2)
                            c_us = time_cuda(contig_fn, args.warmup, args.iterations)
                            if c_us < best_us:
                                best_us = c_us
                                best_cfg = "sm90_contig_a128"
                        except Exception as ce:
                            print(f"  [contig skip M={m}]: {ce}", flush=True)
                        del glayout, out_c

                    # 4. Hopper SM90 masked path only as fallback if contig was unavailable
                    if best_us > 1e17:
                        m_pad = ((m + 63) // 64) * 64
                        a_pad = torch.zeros((1, m_pad, k), device="cuda", dtype=torch.bfloat16)
                        a_pad[0, :m].copy_(a)
                        out_pad = torch.empty((1, m_pad, n), device="cuda", dtype=torch.bfloat16)
                        masked_m = torch.tensor([m], dtype=torch.int32, device="cuda")

                        def masked_fn():
                            return hybrid_block_sparse_grouped_masked_wgmma_tma(
                                a_pad, packed_e1, masked_m, out=out_pad, expected_m=m
                            )

                        masked_fn()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(out_pad[0, :m], ref, rtol=2e-2, atol=2e-2)
                        m_us = time_cuda(masked_fn, args.warmup, args.iterations)
                        if m_us < best_us:
                            best_us = m_us
                            best_cfg = f"sm90_masked_em{m}"
                        del a_pad, out_pad, masked_m

                    sp = mm_us / best_us
                    all_speedups.append(sp)

                    writer.writerow({
                        "model": model, "projection": proj, "backend": "lattice_hopper_2d",
                        "M": m, "N": n, "K": k, "dtype": "bf16",
                        "config": best_cfg,
                        "latency_us": f"{best_us:.2f}",
                        "effective_tflops": f"{flops / (best_us * 1e6):.2f}",
                    })
                    writer.writerow({
                        "model": model, "projection": proj, "backend": "cublas_mm",
                        "M": m, "N": n, "K": k, "dtype": "bf16",
                        "config": "torch.mm",
                        "latency_us": f"{mm_us:.2f}",
                        "effective_tflops": f"{flops / (mm_us * 1e6):.2f}",
                    })

                    # 5. SlideSparse & Ideal-SlideSparse baselines
                    ss_str = ""
                    if w_slide is not None:
                        try:
                            slide_op = SlideSparseBatch(w_slide, m)
                            a_3d = a.unsqueeze(0)
                            a_slide_pre = slide_activation_2_of_8(a_3d).contiguous()
                            slide_op(a_slide_pre)
                            torch.cuda.synchronize()
                            ideal_ss_us = time_cuda(lambda: slide_op(a_slide_pre), args.warmup, args.iterations)
                            ss_us = time_cuda(
                                lambda: slide_op(slide_activation_2_of_8(a_3d).contiguous()),
                                args.warmup, args.iterations,
                            )
                            writer.writerow({
                                "model": model, "projection": proj, "backend": "slidesparse",
                                "M": m, "N": n, "K": k, "dtype": "bf16",
                                "config": "slidesparse_2of8_cusparselt",
                                "latency_us": f"{ss_us:.2f}",
                                "effective_tflops": f"{flops / (ss_us * 1e6):.2f}",
                            })
                            writer.writerow({
                                "model": model, "projection": proj, "backend": "ideal_slidesparse",
                                "M": m, "N": n, "K": k, "dtype": "bf16",
                                "config": "slidesparse_2of8_gemm_only",
                                "latency_us": f"{ideal_ss_us:.2f}",
                                "effective_tflops": f"{flops / (ideal_ss_us * 1e6):.2f}",
                            })
                            ss_str = f"  ss={ss_us:7.1f}us  ideal_ss={ideal_ss_us:7.1f}us"
                            slide_op.close()
                            del slide_op, a_3d, a_slide_pre
                        except Exception as e:
                            ss_str = f"  [ss err: {e}]"

                    print(
                        f"  M={m:4d}: cuBLAS={mm_us:7.1f}us  LATTICE={best_us:7.1f}us "
                        f"({best_cfg:28s})  sp={sp:.3f}x{ss_str}",
                        flush=True,
                    )
                    handle.flush()
                    del a, out, ref
                    torch.cuda.empty_cache()

                del packed, packed_e1, dense_w, wt, w_slide
                torch.cuda.empty_cache()

    geomean = math.exp(sum(math.log(s) for s in all_speedups) / len(all_speedups))
    print(f"\n=== DONE: {len(all_speedups)} configs, GeoMean speedup over cuBLAS = {geomean:.3f}x ===", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Hopper 2D HiBNM GEMM on Dense LLM shapes.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=sorted(DENSE_MODEL_SPECS))
    parser.add_argument("--projections", nargs="+", default=["gate_up", "down"], choices=sorted(PROJECTIONS))
    parser.add_argument("--m-values", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-slidesparse", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "benchmarks/results_dense_2d_h20.csv"))
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
