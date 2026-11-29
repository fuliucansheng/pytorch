# Native Windows ARM64 FP8 benchmark device-event validation

AI-assisted reviewer documentation; no product or test code is changed.

## Scope and prerequisites

This recipe selects four existing layer-normalization/FP8 benchmark variants:
both float8 formats and both keepdim values at shape 4,2048,4096. Keep that
shape and all four parameterizations. Use native ARM64 Python/PyTorch, CUDA,
an FP8-capable CUDA device, a compatible Inductor/Triton toolchain, and a
profiler build with working device-event capture and matching CUPTI DLLs.
Follow the public contributing guide for test dependencies.

## Selector recipe

Run PowerShell from the repository root at the source revision linked below,
using the native interpreter and dependencies belonging to that checkout.
First inspect runtime identity; then collect the exact selection:

```powershell
python -B -c "import sysconfig, torch; print(sysconfig.get_platform(), torch.__version__, torch.version.git_version, torch.version.cuda, torch._C.has_lapack, torch.cuda.is_available())"

$selectors = @(
    'test/inductor/test_fp8.py::TestFP8TypesCUDA::test_layernorm_fp8_quant_benchmark_float8_e4m3fn_shape_4,2048,4096_keepdim_False_cuda',
    'test/inductor/test_fp8.py::TestFP8TypesCUDA::test_layernorm_fp8_quant_benchmark_float8_e4m3fn_shape_4,2048,4096_keepdim_True_cuda',
    'test/inductor/test_fp8.py::TestFP8TypesCUDA::test_layernorm_fp8_quant_benchmark_float8_e5m2_shape_4,2048,4096_keepdim_False_cuda',
    'test/inductor/test_fp8.py::TestFP8TypesCUDA::test_layernorm_fp8_quant_benchmark_float8_e5m2_shape_4,2048,4096_keepdim_True_cuda'
)
python -B -m pytest --collect-only -q -p no:cacheprovider @selectors
```

Expect exactly 4 unique selectors. A source revision, missing optional
dependency or unsupported capability can change collection; retain that
diagnostic instead of substituting another selector.

For an intentional native workload execution, keep the same array and run:

```powershell
python -B -m pytest -v -p no:cacheprovider @selectors
```

The execution command is not the bounded collection check. Preserve the
original test bodies, workload sizes and assertions when reporting its result.

## Interpreting results

Collection verifies names only. A benchmark run must reach its original
profiling consumer, obtain usable CUDA timing events, and exit normally.
Do not suppress the missing-device-events error or replace the profiler
consumer with wall-clock timing to obtain a pass.

These benchmark methods do not include the adjacent numerical-accuracy
assertions. Their completion is not FP8 accuracy acceptance, a speedup claim,
or proof of the cause of an earlier capture failure. Raw event arrays must be
retained explicitly if a later investigation needs them; a printed duration
does not reconstruct those events. Keep independent positive and negative
profiler controls distinct from the four original benchmark variants.

## Public source

- [test/inductor/test_fp8.py](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/test/inductor/test_fp8.py)
- [Test prerequisites and contribution workflow](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/CONTRIBUTING.md)
