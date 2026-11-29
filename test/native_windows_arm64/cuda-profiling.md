# Native Windows ARM64 CUDA-only profiling validation

AI-assisted reviewer documentation; no product or test code is changed.

## Scope and prerequisites

This recipe selects seven existing CUDA tests: one non-blocking copy test and
six addmm dispatch/dtype cases. Use native ARM64 Python and PyTorch with CUDA
and Kineto support, a supported device/driver, and matching CUDA and CUPTI
runtime DLLs. Follow the public contributing guide for test dependencies.

The legacy autograd profiler and Kineto profiler have different capability
contracts. Do not remove the CUDA-only configuration, enable CPU profiling
to bypass a legacy-profiler error, or replace the numerical assertions.

## Selector recipe

Run PowerShell from the repository root at the source revision linked below,
using the native interpreter and dependencies belonging to that checkout.
First inspect runtime identity; then collect the exact selection:

```powershell
python -B -c "import sysconfig, torch; print(sysconfig.get_platform(), torch.__version__, torch.version.git_version, torch.version.cuda, torch._C.has_lapack, torch.cuda.is_available())"

$selectors = @(
    'test/inductor/test_torchinductor.py::GPUTests::test_copy_non_blocking_is_pinned_use_cat_False_cuda',
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_addmm_out_distinct_c_and_d_float_out_reduced_input_cuda_bfloat16',
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_addmm_out_distinct_c_and_d_float_out_reduced_input_cuda_float16',
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_addmm_out_distinct_c_and_d_is_selected_cuda_bfloat16',
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_addmm_out_distinct_c_and_d_is_selected_cuda_float16',
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_addmm_out_distinct_c_and_d_not_selected_for_fp32_cuda_float32',
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_addmm_out_distinct_c_and_d_not_selected_for_fp32_cuda_float64'
)
python -B -m pytest --collect-only -q -p no:cacheprovider @selectors
```

Expect exactly 7 unique selectors. A source revision, missing optional
dependency or unsupported capability can change collection; retain that
diagnostic instead of substituting another selector.

For an intentional native workload execution, keep the same array and run:

```powershell
python -B -m pytest -v -p no:cacheprovider @selectors
```

The execution command is not the bounded collection check. Preserve the
original test bodies, workload sizes and assertions when reporting its result.

## Interpreting results

Collection is not profiling execution. When executing, retain every original
selector's setup/call/teardown and numerical result. A positive profiling check
requires actual CUDA events for the path under test, not just a zero exit code
or a nonempty CPU event list. Keep an independently minimal profiler control
separate from the seven original selectors. No latency improvement or root
cause follows from a successful run on a newer environment.

## Public source

- [test/inductor/test_torchinductor.py](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/test/inductor/test_torchinductor.py)
- [test/test_linalg.py](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/test/test_linalg.py)
- [Test prerequisites and contribution workflow](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/CONTRIBUTING.md)
