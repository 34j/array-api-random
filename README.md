# array API random

<p align="center">
  <a href="https://github.com/34j/array-api-random/actions/workflows/ci.yml?query=branch%3Amain">
    <img src="https://img.shields.io/github/actions/workflow/status/34j/array-api-random/ci.yml?branch=main&label=CI&logo=github&style=flat-square" alt="CI Status" >
  </a>
  <a href="https://array-api-random.readthedocs.io">
    <img src="https://img.shields.io/readthedocs/array-api-random.svg?logo=read-the-docs&logoColor=fff&style=flat-square" alt="Documentation Status">
  </a>
</p>
<p align="center">
  <a href="https://codecov.io/gh/34j/array-api-random">
    <img src="https://img.shields.io/codecov/c/github/34j/array-api-random.svg?logo=codecov&logoColor=fff&style=flat-square" alt="Test coverage percentage">
  </a>
  <a href="https://github.com/astral-sh/uv">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv">
  </a>
  <a href="https://github.com/astral-sh/ruff">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff">
  </a>
  <a href="https://github.com/j178/prek">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json" alt="prek">
  </a>
</p>
<p align="center">
  <a href="https://pypi.org/project/array-api-random/">
    <img src="https://img.shields.io/pypi/v/array-api-random.svg?logo=python&logoColor=fff&style=flat-square" alt="PyPI Version">
  </a>
  <img src="https://img.shields.io/pypi/pyversions/array-api-random.svg?style=flat-square&logo=python&amp;logoColor=fff" alt="Supported Python versions">
  <img src="https://img.shields.io/pypi/l/array-api-random.svg?style=flat-square" alt="License">
</p>

---

**Documentation**: <a href="https://array-api-random.readthedocs.io" target="_blank">https://array-api-random.readthedocs.io </a>

**Source Code**: <a href="https://github.com/34j/array-api-random" target="_blank">https://github.com/34j/array-api-random </a>

---

Unopinionated random sampling in array API

## Installation

Install this via pip (or your favourite package manager):

```shell
pip install array-api-random
```

## Usage

Every sampling function takes:

- `rng` as its first positional argument (an `int` seed, a backend-native generator or JAX key, or `None` on non-JAX backends).
- `xp`, `device`, and `dtype` as keyword-only arguments.

Inside a function that draws more than once, derive independent child RNGs with `split` or `RngStream`.

`split(rng, n)` derives `n` independent child seeds, keys, or generators:

```python
from types import ModuleType
from typing import Any

from array_api.latest import Array, ArrayNamespace
import array_api_random as xpr


def uniform_xy(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> tuple[Array[Any, Any], Array[Any, Any]]:
    rng_x, rng_y = xpr.split(rng, 2)
    x = xpr.uniform(rng_x, shape, xp=xp, device=device, dtype=dtype)
    y = xpr.uniform(rng_y, shape, xp=xp, device=device, dtype=dtype)
    return x, y
```

`RngStream(rng)` wraps `rng` in a stateful stream (`stream()` returns one child; `stream(n)` returns a tuple of `n`):

```python
def uniform_xy_stream(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> tuple[Array[Any, Any], Array[Any, Any]]:
    stream = xpr.RngStream(rng)
    x = xpr.uniform(stream(), shape, xp=xp, device=device, dtype=dtype)
    y = xpr.uniform(stream(), shape, xp=xp, device=device, dtype=dtype)
    return x, y
```

Passing an `int` seed (or a JAX key) is stateless. Repeated calls with `42` return equal arrays:

```python
import numpy as np

xp = np

x1 = xpr.uniform(42, (10,), xp=xp, device="cpu", dtype=xp.float32)
x2 = xpr.uniform(42, (10,), xp=xp, device="cpu", dtype=xp.float32)
assert xp.all(x1 == x2)
```

`default_rng(rng, *, xp, device)` creates or passes through a backend-native generator or JAX key. On stateful backends (NumPy, PyTorch, CuPy, Dask), reusing it advances its state on each call:

```python
rng = xpr.default_rng(42, xp=xp, device="cpu")
a1 = xpr.uniform(rng, (10,), xp=xp, device="cpu", dtype=xp.float32)
a2 = xpr.uniform(rng, (10,), xp=xp, device="cpu", dtype=xp.float32)
assert not xp.all(a1 == a2)
```

`RngStream` gives the same sequential behavior from any seed, key, or generator:

```python
stream = xpr.RngStream(42)
s1 = xpr.uniform(stream(), (10,), xp=xp, device="cpu", dtype=xp.float32)
s2 = xpr.uniform(stream(), (10,), xp=xp, device="cpu", dtype=xp.float32)
assert not xp.all(s1 == s2)
```

`fold_in(rng, data)` mixes an integer tag into `rng` in O(1) time without mutating it, so the same tag reproduces the same draw even for a stateful generator:

```python
f1 = xpr.uniform(xpr.fold_in(rng, 100), (4,), xp=xp, device="cpu", dtype=xp.float32)
f2 = xpr.uniform(xpr.fold_in(rng, 100), (4,), xp=xp, device="cpu", dtype=xp.float32)
f3 = xpr.uniform(xpr.fold_in(rng, 101), (4,), xp=xp, device="cpu", dtype=xp.float32)
assert xp.all(f1 == f2)
assert not xp.all(f1 == f3)
```

## Dropped

- NumPy / CuPy / Dask:
  - `shuffle`: mutates in place (incompatible with JAX).
  - `bytes`: returns Python `bytes` instead of an array (use `bits` with `uint8`).
  - `bit_generator`: NumPy internal state (use `default_rng`).
  - `permuted`: batched permutation helper; compose from `permutation`.
  - `power`: same as `beta(a=a, b=1)` or `uniform ** (1 / a)`.
  - `triangular`: piecewise `sqrt(uniform)`.
  - `multivariate_normal`: affine transform `mean + L @ normal`.
  - `hypergeometric`, `logseries`, `multinomial`, `multivariate_hypergeometric`, `negative_binomial`, `noncentral_chisquare`, `noncentral_f`, `vonmises`, `wald`, `zipf`: not widely available natively across backends.
- PyTorch:
  - `rand_like`, `randn_like`, `randint_like`: wrappers that infer `shape`, `dtype`, and `device`.
  - `quasirandom`: quasi-Monte Carlo engine, not a PRNG.
  - `torch.distributions`: does not accept a `torch.Generator`.
- JAX:
  - `rademacher`: trivial from `bernoulli(p=0.5)`.
  - `ball`, `double_sided_maxwell`, `generalized_normal`, `loggamma`, `maxwell`, `orthogonal`, `truncated_normal`: JAX-only without native support in other backends.
  - `Key`, `PRNGKey`, `key`, `clone`, `key_data`, `key_dtype`, `key_impl`, `wrap_key_data`: JAX key internals (use `default_rng`, `split`, `fold_in`).

## Renamed

- `standard_normal`, `standard_exponential`, `standard_gamma`, `standard_cauchy`, `standard_t` (NumPy / CuPy / Dask) -> `normal`, `exponential`, `gamma`, `cauchy`, `t`
- `random` (NumPy / CuPy / Dask), `rand` (PyTorch) -> `uniform`
- `randint` (PyTorch / JAX) -> `integers`
- `randperm` (PyTorch) -> `permutation`
- `spawn` (NumPy / Dask) -> `split`
- `weibull_min` (JAX) -> `weibull`
- `log_normal_` (PyTorch) -> `lognormal`
- `pareto` (NumPy / CuPy / Dask): shifted by `+1` to Type I on $[1, \infty)$ to match JAX
