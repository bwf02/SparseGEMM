"""Benchmark Ampere (SM80/SM86) LATTICE cp.async kernel vs MoE baselines (excluding DeepGEMM)."""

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

from cublas_grouped import CublasGrouped  # noqa: E402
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
    hybrid_block_sparse_grouped_masked_ampere_cp_async,
)


@dataclass(frozen=True)
class ModelSpec:
    experts: int
    top_k: int
    hidden: int
    expert_intermediate: int


MODEL_SPECS = {
    "qwen15": ModelSpec(60, 4, 2048, 1408),
    "deepseek_v2_lite": ModelSpec(64, 6, 2048, 1408),
    "qwen3_30b": ModelSpec(128, 8, 2048, 768),
    "mixtral_8x7b": ModelSpec(8, 2, 4096, 14336),
    "llama4_scout": ModelSpec(16, 1, 5120, 8192),
}

DEFAULT_MODELS = ["qwen15", "deepseek_v2_lite", "qwen3_30b", "llama4_scout"]

PROJECTIONS = {
    "gate_up": lambda spec: (2 * spec.expert_intermediate, spec.hidden),
    "down": lambda spec: (spec.hidden, spec.expert_intermediate),
}


def balanced_counts(tokens: int, spec: ModelSpec, device: str) -> torch.Tensor:
    routed_rows = tokens * spec.top_k
    base, remainder = divmod(routed_rows, spec.experts)
    counts = torch.full((spec.experts,), base, device=device, dtype=torch.int32)
    if remainder:
        counts[:remainder] += 1
    return counts


def make_hybrid_mask(weight: torch.Tensor, layout: HybridBlockSparseLayout) -> torch.Tensor:
    mask = torch.zeros_like(weight, dtype=torch.bool)
    block_rows = weight.shape[-2] // layout.block_h
    block_columns = weight.shape[-1] // layout.block_w
    for block_row in range(block_rows):
        row_start = block_row * layout.block_h
        for group_start in range(0, block_columns, layout.block_m):
            for local_block in range(layout.block_n):
                column_start = (group_start + local_block) * layout.block_w
                block = mask[
                    :, row_start : row_start + layout.block_h,
                    column_start : column_start + layout.block_w,
                ].reshape(weight.shape[0], layout.block_h, -1, 4)
                block[..., 2:] = True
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


def append_result(
    writer, model: str, projection: str, backend: str, tokens: int,
    spec: ModelSpec, n: int, k: int, counts: torch.Tensor, capacity: int,
    latency_us: float, scheduler: str, dtype: str, computed_m: int | None = None,
) -> None:
    valid_m = int(counts.sum().item())
    logical_flops = 2 * valid_m * n * k
    writer.writerow({
        "model": model,
        "projection": projection,
        "backend": backend,
        "token_bs": tokens,
        "num_experts": spec.experts,
        "active_experts": int(counts.ne(0).sum().item()),
        "top_k": spec.top_k,
        "valid_expert_m": valid_m,
        "computed_expert_m": valid_m if computed_m is None else computed_m,
        "max_expert_m": int(counts.max().item()),
        "capacity_m": capacity,
        "N": n,
        "K": k,
        "dtype": dtype,
        "scheduler": scheduler,
        "latency_us": f"{latency_us:.3f}",
        "effective_tflops": f"{logical_flops / (latency_us * 1e-6) / 1e12:.3f}",
    })


def run_benchmark(args: argparse.Namespace) -> None:
    fields = [
        "model", "projection", "backend", "token_bs", "num_experts",
        "active_experts", "top_k",
        "valid_expert_m", "computed_expert_m", "max_expert_m", "capacity_m",
        "N", "K", "dtype",
        "scheduler", "latency_us", "effective_tflops",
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
            spec = MODEL_SPECS[model]
            for projection in args.projections:
                n, k = PROJECTIONS[projection](spec)
                print(f"\n=== {model} {projection}: E={spec.experts}, N={n}, K={k} ===", flush=True)
                results_by_bs = {bs: {} for bs in args.batch_sizes}

                # Phase A: LATTICE + cuBLAS Grouped + cuBLAS BMM (pack on CPU to avoid GPU peak OOM on large models)
                if any(b in args.baselines for b in ("lattice", "cublas_grouped", "torch_bmm")):
                    torch.manual_seed(args.seed)
                    layout = HybridBlockSparseLayout(64, 64, 1, 2)
                    source_cpu = torch.randn(spec.experts, n, k, device="cpu", dtype=torch.bfloat16) * 0.1
                    packed_cpu = dense_to_hybrid_block_sparse(source_cpu, make_hybrid_mask(source_cpu, layout), layout)
                    del source_cpu
                    from sparse_gemm.hybrid_sparse import HybridBlockSparseWeight
                    packed = HybridBlockSparseWeight(
                        original_shape=packed_cpu.original_shape,
                        layout=packed_cpu.layout,
                        block_selector=packed_cpu.block_selector.cuda(),
                        dense_values=packed_cpu.dense_values.cuda(),
                        sparse_values=packed_cpu.sparse_values.cuda(),
                        sparse_metadata=packed_cpu.sparse_metadata.cuda(),
                        hardware_metadata=packed_cpu.hardware_metadata.cuda() if packed_cpu.hardware_metadata is not None else None,
                    )
                    dense_weight_cpu = packed_cpu.to_dense().contiguous()
                    del packed_cpu
                    dense_weight = dense_weight_cpu.cuda()
                    del dense_weight_cpu
                    weight_t = dense_weight.transpose(1, 2)
                    torch.cuda.empty_cache()

                    for tokens in args.batch_sizes:
                        counts = balanced_counts(tokens, spec, "cuda")
                        expected_m = int(counts.max().item())
                        capacity = max(32, math.ceil(expected_m / 32) * 32)
                        activation = torch.randn(
                            spec.experts, capacity, k, device="cuda", dtype=torch.bfloat16
                        ) * 0.1
                        out_buf = torch.empty(
                            spec.experts, capacity, n, device="cuda", dtype=torch.bfloat16
                        )
                        ref_out = torch.bmm(activation, weight_t) if tokens <= 128 else None

                        if "lattice" in args.baselines:
                            if args.tile_m:
                                tm = args.tile_m
                            elif expected_m <= 32:
                                tm = 32
                            elif expected_m >= 256 and n >= 128:
                                tm = 128
                            else:
                                tm = 64
                            tn = args.tile_n if args.tile_n else (64 if tm == 32 else 128)
                            ns = args.num_stages if args.num_stages else (3 if (tn == 64 or (tm == 128 and tn == 128)) else 2)
                            lattice_fn = lambda: hybrid_block_sparse_grouped_masked_ampere_cp_async(
                                activation, packed, counts, out=out_buf,
                                expected_m=expected_m, tile_m=tm, tile_n=tn, num_stages=ns,
                            )
                            lattice_fn()
                            torch.cuda.synchronize()
                            if ref_out is not None:
                                for expert, rows in enumerate(counts.tolist()):
                                    if rows:
                                        torch.testing.assert_close(
                                            out_buf[expert, :rows], ref_out[expert, :rows],
                                            rtol=2e-2, atol=2e-2,
                                        )
                            lat = time_cuda(lattice_fn, args.warmup, args.iterations)
                            results_by_bs[tokens]["lattice_ampere"] = lat
                            append_result(
                                writer, model, projection, "lattice_ampere", tokens, spec, n, k,
                                counts, capacity, lat, f"cp_async_bm{tm}_bn{tn}_s{ns}", "bf16",
                            )

                        if "cublas_grouped" in args.baselines:
                            cublas_fn = CublasGrouped(activation, dense_weight, counts, out_buf)
                            try:
                                cublas_fn()
                                torch.cuda.synchronize()
                                if ref_out is not None:
                                    for expert, rows in enumerate(counts.tolist()):
                                        if rows:
                                            torch.testing.assert_close(
                                                out_buf[expert, :rows], ref_out[expert, :rows],
                                                rtol=2e-2, atol=2e-2,
                                            )
                                lat = time_cuda(cublas_fn, args.warmup, args.iterations)
                                results_by_bs[tokens]["cublas_grouped"] = lat
                                append_result(
                                    writer, model, projection, "cublas_grouped", tokens, spec, n, k,
                                    counts, capacity, lat, "actual_m_grouped", "bf16",
                                )
                            finally:
                                cublas_fn.close()
                            del cublas_fn

                        if "torch_bmm" in args.baselines:
                            bmm_fn = lambda: torch.bmm(activation, weight_t, out=out_buf)
                            lat = time_cuda(bmm_fn, args.warmup, args.iterations)
                            results_by_bs[tokens]["cublas_bmm"] = lat
                            append_result(
                                writer, model, projection, "cublas_bmm", tokens, spec, n, k,
                                counts, capacity, lat, "strided_batch", "bf16",
                                computed_m=spec.experts * capacity,
                            )

                        del activation, out_buf, ref_out
                        torch.cuda.empty_cache()
                    del packed, dense_weight, weight_t
                    torch.cuda.empty_cache()

                # Phase B: SlideSparse (cuSPARSELt) & cuSPARSELt Native 2:4 (prune on CPU to avoid GPU peak OOM!)
                if "cusparselt" in args.baselines:
                    torch.manual_seed(args.seed)
                    src_cpu = torch.randn(spec.experts, n, k, device="cpu", dtype=torch.bfloat16) * 0.1
                    w28_cpu = prune_2_of_8(src_cpu)
                    w24_cpu = prune_2_of_4(src_cpu)
                    del src_cpu
                    slided_w = slide_weight_2_of_8(w28_cpu).cuda()
                    del w28_cpu
                    w24 = w24_cpu.cuda()
                    del w24_cpu
                    torch.cuda.empty_cache()

                    for tokens in args.batch_sizes:
                        counts = balanced_counts(tokens, spec, "cuda")
                        expected_m = int(counts.max().item())
                        ext_cap = max(8, math.ceil(expected_m / 8) * 8)
                        ext_act = torch.randn(spec.experts, ext_cap, k, device="cuda", dtype=torch.bfloat16) * 0.1
                        try:
                            ss = SlideSparseBatch(slided_w, ext_cap)
                            s_act = slide_activation_2_of_8(ext_act)
                            lat = time_cuda(lambda: ss(s_act), args.warmup, args.iterations)
                            lat_act = time_cuda(lambda: ss(slide_activation_2_of_8(ext_act)), args.warmup, args.iterations)
                            results_by_bs[tokens]["slidesparse_cusparselt"] = lat
                            append_result(
                                writer, model, projection, "slidesparse_cusparselt", tokens,
                                spec, n, k, counts, ext_cap, lat, "strided_batch", "bf16",
                                computed_m=spec.experts * ext_cap,
                            )
                            append_result(
                                writer, model, projection, "slidesparse_cusparselt_with_activation", tokens,
                                spec, n, k, counts, ext_cap, lat_act, "activation_slide_plus_strided_batch", "bf16",
                                computed_m=spec.experts * ext_cap,
                            )
                            ss.close()
                            del ss, s_act

                            nlt = SlideSparseBatch(w24, ext_cap)
                            lat24 = time_cuda(lambda: nlt(ext_act), args.warmup, args.iterations)
                            results_by_bs[tokens]["cusparselt_native_2to4"] = lat24
                            append_result(
                                writer, model, projection, "cusparselt_native_2to4", tokens,
                                spec, n, k, counts, ext_cap, lat24, "strided_batch", "bf16",
                                computed_m=spec.experts * ext_cap,
                            )
                            nlt.close()
                            del nlt
                        except Exception as exc:
                            print(f"  [warn] cuSPARSELt failed at BS={tokens}: {exc}", flush=True)
                        del ext_act
                        torch.cuda.empty_cache()
                    del slided_w, w24
                    torch.cuda.empty_cache()

                # Phase C: Sputnik Batched SpMM (isolated VRAM!)
                if "sputnik" in args.baselines:
                    torch.manual_seed(args.seed)
                    src = torch.randn(spec.experts, n, k, device="cuda", dtype=torch.float16) * 0.1
                    w_sp = prune_2_of_8(src)
                    del src
                    torch.cuda.empty_cache()
                    for tokens in args.batch_sizes:
                        counts = balanced_counts(tokens, spec, "cuda")
                        expected_m = int(counts.max().item())
                        ext_cap = max(8, math.ceil(expected_m / 8) * 8)
                        s_act = torch.randn(spec.experts, ext_cap, k, device="cuda", dtype=torch.float16) * 0.1
                        try:
                            sp = SputnikBatch(w_sp, ext_cap)
                            prep = sp.prepare_activation(s_act)
                            lat = time_cuda(lambda: sp.run_prepared(prep), args.warmup, args.iterations)
                            results_by_bs[tokens]["sputnik_batch"] = lat
                            append_result(
                                writer, model, projection, "sputnik_batch", tokens,
                                spec, n, k, counts, ext_cap, lat, "grid_z_batch", "fp16",
                                computed_m=spec.experts * ext_cap,
                            )
                            del sp, prep
                        except Exception as exc:
                            print(f"  [warn] Sputnik failed at BS={tokens}: {exc}", flush=True)
                        del s_act
                        torch.cuda.empty_cache()
                    del w_sp
                    torch.cuda.empty_cache()

                for tokens in args.batch_sizes:
                    r = results_by_bs[tokens]
                    counts = balanced_counts(tokens, spec, "cpu")
                    max_m = int(counts.max().item())
                    print(
                        f"  BS={tokens:5d} (maxM={max_m:4d}): "
                        f"LATTICE={r.get('lattice_ampere', float('nan')):7.1f} us | "
                        f"cuBLAS-Grp={r.get('cublas_grouped', float('nan')):7.1f} us | "
                        f"cuBLAS-BMM={r.get('cublas_bmm', float('nan')):7.1f} us | "
                        f"SlideSparse={r.get('slidesparse_cusparselt', float('nan')):7.1f} us | "
                        f"cuSPARSELt-2:4={r.get('cusparselt_native_2to4', float('nan')):7.1f} us | "
                        f"Sputnik={r.get('sputnik_batch', float('nan')):7.1f} us",
                        flush=True,
                    )
                handle.flush()
    print(f"\nSaved results to: {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_SPECS, default=DEFAULT_MODELS)
    parser.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS))
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+",
        default=[8, 16, 32, 64, 128, 4096, 8192, 16384, 32768],
    )
    parser.add_argument(
        "--baselines", nargs="+",
        choices=("lattice", "cublas_grouped", "torch_bmm", "cusparselt", "sputnik"),
        default=["lattice", "cublas_grouped", "torch_bmm", "cusparselt", "sputnik"],
    )
    parser.add_argument("--tile-m", type=int, default=0, choices=(0, 32, 64, 128))
    parser.add_argument("--tile-n", type=int, default=0, choices=(0, 64, 128))
    parser.add_argument("--num-stages", type=int, default=0, choices=(0, 2, 3, 4))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default="/tmp/moe_ampere_baselines.csv")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
