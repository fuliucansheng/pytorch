# Native Windows ARM64 complex128 low-rank SVD validation

AI-assisted reviewer documentation; no product or test code is changed.

## Scope and prerequisites

This recipe selects the existing CUDA complex128 low-rank SVD parent test.
Keep its dense/sparse, batched, rank, size, iteration and tolerance settings
unchanged. Use native ARM64 Python/PyTorch with CUDA and LAPACK enabled, a
supported device/driver, and the matching linear-algebra runtime DLLs.
Follow the public contributing guide for test dependencies.

## Selector recipe

Run PowerShell from the repository root at the source revision linked below,
using the native interpreter and dependencies belonging to that checkout.
First inspect runtime identity; then collect the exact selection:

```powershell
python -B -c "import sysconfig, torch; print(sysconfig.get_platform(), torch.__version__, torch.version.git_version, torch.version.cuda, torch._C.has_lapack, torch.cuda.is_available())"

$selectors = @(
    'test/test_linalg.py::TestLinalgDeviceCUDA::test_svd_lowrank_cuda_complex128'
)
python -B -m pytest --collect-only -q -p no:cacheprovider @selectors
```

Expect exactly 1 unique selectors. A source revision, missing optional
dependency or unsupported capability can change collection; retain that
diagnostic instead of substituting another selector.

For an intentional native workload execution, keep the same array and run:

```powershell
python -B -m pytest -v -p no:cacheprovider @selectors
```

The execution command is not the bounded collection check. Preserve the
original test bodies, workload sizes and assertions when reporting its result.

## Interpreting results

Collection does not execute the parent test's subtests or assertions. Record
the original parent outcome, subtest/assertion outcomes where available,
normal process exit, timeout status and native source/library identities.
Repeated executions of this parent remain one unique original selector.

A passing serial execution does not explain or rule out a distributed worker
crash. Investigating a crash requires the failing process and environment
evidence; do not infer a fix from a non-reproduction. This guide does not
change the original tests or assert a historical root cause.

## Public source

- [test/test_linalg.py](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/test/test_linalg.py)
- [Test prerequisites and contribution workflow](https://github.com/pytorch/pytorch/blob/9e4b463a08877e03851a8fd47a7e463c5465d862/CONTRIBUTING.md)
