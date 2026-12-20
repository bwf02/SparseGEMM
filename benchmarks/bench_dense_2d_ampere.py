"""Benchmark Ampere (SM80/SM86) LATTICE 2D HiBNM GEMM vs Dense/Sparse baselines on LLM FFN shapes."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/moe_batch"))

from moe_batch_baselines import (  # noqa: E402
    SlideSparseBatch,
    SputnikBatch,
    prune_2_of_4,
    prune_2_of_8,
    slide_activation_2_of_8,
    slide_weight_2_of_8,
)
from sparse_gemm.hybrid_sparse import (  # noqa: E402
    HybridBlockSparseLayout,
    dense_to_hybrid_block_sparse,
    hybrid_block_sparse_gemm_ampere_cp_async,
)
from sparse_gemm.hybrid_sparse.kernel import describe_sm80_dense_2d_config
import deep_gemm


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
    print(f"GPU: {gpu_name} (SM{cc[0]}{cc[1]})", flush=True)

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for model in args.models:
            spec = DENSE_MODEL_SPECS[model]
            for proj in args.projections:
                n, k = PROJECTIONS[proj](spec)
                print(f"\n=== {model} {proj}: N={n}, K={k} ===", flush=True)
                res_by_m = {m: {} for m in args.m_values}

                # Phase A: LATTICE 2D + cuBLAS (torch.mm)
                torch.manual_seed(args.seed)
                layout = HybridBlockSparseLayout(64, 64, 1, 2)
                src = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
                packed = dense_to_hybrid_block_sparse(src, make_hybrid_mask_2d(src, layout), layout)
                del src
                dense_w = packed.to_dense().contiguous()
                wt = dense_w.t().contiguous()
                torch.cuda.empty_cache()

                for m in args.m_values:
                    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
                    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
                    ref = torch.mm(a, wt)

                    if m <= 32:
                        tm, tn, ns = 32, 64, 3
                    elif m >= 128 and n >= 128:
                        tm, tn, ns = 128, 128, 3
                    else:
                        tm, tn, ns = 64, 128, 2
                    lat_fn = lambda: hybrid_block_sparse_gemm_ampere_cp_async(
                        a, packed, out=out
                    )
                    lat_fn()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
                    lat_us = time_cuda(lat_fn, args.warmup, args.iterations)
                    if cc == (8, 0):
                        deep_gemm._C.reset_sm80_l2_persist()
                    res_by_m[m]["lattice_ampere_2d"] = lat_us

                    mm_fn = lambda: torch.mm(a, wt, out=out)
                    mm_us = time_cuda(mm_fn, args.warmup, args.iterations)
                    res_by_m[m]["cublas_mm"] = mm_us

                    flops = 2 * m * n * k
                    writer.writerow({
                        "model": model, "projection": proj, "backend": "lattice_ampere_2d",
                        "M": m, "N": n, "K": k, "dtype": "bf16",
                        "config": describe_sm80_dense_2d_config(m, n, k) if cc == (8, 0) else f"cp_async_bm{tm}_bn{tn}_s{ns}",
                        "latency_us": f"{lat_us:.3f}",
                        "effective_tflops": f"{flops / (lat_us * 1e-6) / 1e12:.3f}",
                    })
                    writer.writerow({
                        "model": model, "projection": proj, "backend": "cublas_mm",
                        "M": m, "N": n, "K": k, "dtype": "bf16",
                        "config": "torch_mm",
                        "latency_us": f"{mm_us:.3f}",
                        "effective_tflops": f"{flops / (mm_us * 1e-6) / 1e12:.3f}",
                    })
                    del a, out, ref
                del packed, dense_w, wt
                torch.cuda.empty_cache()

                # Phase B: SlideSparse (cuSPARSELt 6:8->2:4) & cuSPARSELt Native 2:4 (batch=1)
                if "cusparselt" in args.baselines:
                    torch.manual_seed(args.seed)
                    src = torch.randn(1, n, k, device="cuda", dtype=torch.bfloat16) * 0.1
                    w28 = prune_2_of_8(src)
                    w24 = prune_2_of_4(src)
                    del src
                    slided_w = slide_weight_2_of_8(w28)
                    del w28
                    torch.cuda.empty_cache()

                    for m in args.m_values:
                        a = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16) * 0.1
                        flops = 2 * m * n * k
                        try:
                            ss = SlideSparseBatch(slided_w, m)
                            s_a = slide_activation_2_of_8(a)
                            ss_us = time_cuda(lambda: ss(s_a), args.warmup, args.iterations)
                            ss_act_us = time_cuda(lambda: ss(slide_activation_2_of_8(a)), args.warmup, args.iterations)
                            res_by_m[m]["slidesparse_cusparselt"] = ss_us
                            res_by_m[m]["slidesparse_with_act"] = ss_act_us
                            writer.writerow({
                                "model": model, "projection": proj, "backend": "slidesparse_cusparselt",
                                "M": m, "N": n, "K": k, "dtype": "bf16", "config": "batch1",
                                "latency_us": f"{ss_us:.3f}",
                                "effective_tflops": f"{flops / (ss_us * 1e-6) / 1e12:.3f}",
                            })
                            writer.writerow({
                                "model": model, "projection": proj, "backend": "slidesparse_cusparselt_with_activation",
                                "M": m, "N": n, "K": k, "dtype": "bf16", "config": "batch1_with_act",
                                "latency_us": f"{ss_act_us:.3f}",
                                "effective_tflops": f"{flops / (ss_act_us * 1e-6) / 1e12:.3f}",
                            })
                            ss.close()
                            del ss, s_a

                            nlt = SlideSparseBatch(w24, m)
                            n24_us = time_cuda(lambda: nlt(a), args.warmup, args.iterations)
                            res_by_m[m]["cusparselt_native_2to4"] = n24_us
                            writer.writerow({
                                "model": model, "projection": proj, "backend": "cusparselt_native_2to4",
                                "M": m, "N": n, "K": k, "dtype": "bf16", "config": "batch1",
                                "latency_us": f"{n24_us:.3f}",
                                "effective_tflops": f"{flops / (n24_us * 1e-6) / 1e12:.3f}",
                            })
                            nlt.close()
                            del nlt
                        except Exception as exc:
                            print(f"  [warn] cuSPARSELt failed at M={m}: {exc}", flush=True)
                        del a
                        torch.cuda.empty_cache()
                    del slided_w, w24
                    torch.cuda.empty_cache()

                # Phase C: Sputnik (batch=1, 25% sparsity FP16)
                if "sputnik" in args.baselines:
                    torch.manual_seed(args.seed)
                    src = torch.randn(1, n, k, device="cuda", dtype=torch.float16) * 0.1
                    w_sp = prune_2_of_8(src)
                    del src
                    torch.cuda.empty_cache()
                    for m in args.m_values:
                        a = torch.randn(1, m, k, device="cuda", dtype=torch.float16) * 0.1
                        flops = 2 * m * n * k
                        try:
                            sp = SputnikBatch(w_sp, m)
                            prep = sp.prepare_activation(a)
                            sp_us = time_cuda(lambda: sp.run_prepared(prep), args.warmup, args.iterations)
                            res_by_m[m]["sputnik_batch"] = sp_us
                            writer.writerow({
                                "model": model, "projection": proj, "backend": "sputnik_batch",
                                "M": m, "N": n, "K": k, "dtype": "fp16", "config": "batch1",
                                "latency_us": f"{sp_us:.3f}",
                                "effective_tflops": f"{flops / (sp_us * 1e-6) / 1e12:.3f}",
                            })
                            del sp, prep
                        except Exception as exc:
                            print(f"  [warn] Sputnik failed at M={m}: {exc}", flush=True)
                        del a
                        torch.cuda.empty_cache()
                    del w_sp
                    torch.cuda.empty_cache()

                for m in args.m_values:
                    r = res_by_m[m]
                    la = r.get("lattice_ampere_2d", float("nan"))
                    cb = r.get("cublas_mm", float("nan"))
                    sl = r.get("slidesparse_cusparselt", float("nan"))
                    sla = r.get("slidesparse_with_act", float("nan"))
                    lt = r.get("cusparselt_native_2to4", float("nan"))
                    sp = r.get("sputnik_batch", float("nan"))
                    print(
                        f"  M={m:4d}: LATTICE={la:7.1f} us ({cb/la:.2f}x vs cuBLAS) | "
                        f"cuBLAS={cb:7.1f} us | SlideSparse={sl:7.1f} us (w/act={sla:7.1f}) | "
                        f"cuSPARSELt-2:4={lt:7.1f} us | Sputnik={sp:7.1f} us",
                        flush=True,
                    )
                handle.flush()
    print(f"\nSaved results to: {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=DENSE_MODEL_SPECS, default=DEFAULT_MODELS)
    parser.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS))
    parser.add_argument(
        "--m-values", type=int, nargs="+",
        default=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    )
    parser.add_argument(
        "--baselines", nargs="+",
        choices=("cusparselt", "sputnik"),
        default=["cusparselt", "sputnik"],
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default="/tmp/dense_2d_ampere_rtx3090.csv")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
