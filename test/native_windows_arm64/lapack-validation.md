# Native Windows ARM64 LAPACK and CUDA validation

AI-assisted reviewer documentation; no product or test code is changed.

## Scope and prerequisites

This recipe selects 48 existing CUDA linear-algebra tests, including a test
that also exercises CPU LAPACK. Use native ARM64 Python, an ARM64 PyTorch build
with LAPACK and CUDA enabled, and a supported CUDA device and driver. Install
the test dependencies described in the public contributing guide. Make the
build's matching BLAS/LAPACK and CUDA runtime DLLs available to that interpreter.
A CUDA-capable build alone does not establish CPU LAPACK support.

The selectors include dtype and batched variants; do not shorten this recipe
to just the preferred-library selector when claiming the full scope. Other
backends and a clean recursive dependency checkout are separate questions.

## Selector recipe

Run PowerShell from the repository root at the source revision linked below,
using the native interpreter and dependencies belonging to that checkout.
First inspect runtime identity; then collect the exact selection:

```powershell
python -B -c "import sysconfig, torch; print(sysconfig.get_platform(), torch.__version__, torch.version.git_version, torch.version.cuda, torch._C.has_lapack, torch.cuda.is_available())"

$selectors = @(
    'test/test_linalg.py::TestLinalgCudaOnlyCUDA::test_preferred_linalg_library_cuda',
    'test/test_linalg.py::TestLinalgDeviceCUDA::test_linalg_inv_large_batch_cuda_float32',
    'test/test_linalg.py::TestLinalgDeviceCUDA::test_lobpcg_basic_cuda_float64',
    'test/test_linalg.py::TestLinalgDeviceCUDA::test_lobpcg_ortho_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_False_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_False_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_False_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_False_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_True_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_True_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_True_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x32x32_full_matrices_True_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_False_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_False_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_False_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_False_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_True_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_True_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_True_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x33x40_full_matrices_True_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_False_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_False_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_False_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_False_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_True_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_True_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_True_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x40x33_full_matrices_True_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_False_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_False_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_False_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_False_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_True_cuda_complex128',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_True_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_True_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_ill_conditioned_recompute_3x5x3_full_matrices_True_cuda_float64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_scaled_entries_scale_1000000000000_0_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_scaled_entries_scale_1000000000000_0_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_scaled_entries_scale_1e-12_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_scaled_entries_scale_1e-12_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_small_scale_shape0_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_small_scale_shape0_cuda_float32',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_small_scale_shape1_cuda_complex64',
    'test/test_linalg.py::TestLinalgSVDCUDA::test_svd_small_scale_shape1_cuda_float32'
)
python -B -m pytest --collect-only -q -p no:cacheprovider @selectors
```

Expect exactly 48 unique selectors. A source revision, missing optional
dependency or unsupported capability can change collection; retain that
diagnostic instead of substituting another selector.

For an intentional native workload execution, keep the same array and run:

```powershell
python -B -m pytest -v -p no:cacheprovider @selectors
```

The execution command is not the bounded collection check. Preserve the
original test bodies, workload sizes and assertions when reporting its result.

## Interpreting results

Collection verifies selector registration, not LAPACK execution. For execution,
retain the per-selector setup, call and teardown outcomes, native interpreter
and loaded-library identities, source revision and complete command. A skip,
timeout or import failure is not a pass. Report supplemental controls separately
from these 48 selectors. This guide does not establish a product defect or
claim that any backend has been fixed.

## Public source

- [test/test_linalg.py](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/test/test_linalg.py)
- [Test prerequisites and contribution workflow](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/CONTRIBUTING.md)
