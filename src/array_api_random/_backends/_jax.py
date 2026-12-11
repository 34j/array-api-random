import importlib
import math
from functools import cache
from typing import Any

from array_api_compat.common._helpers import is_jax_array


@cache
def jax_modules() -> tuple[Any, Any, Any]:
    return (
        importlib.import_module("jax"),
        importlib.import_module("jax.random"),
        importlib.import_module("jax.numpy"),
    )


def _place(out: Any, device: Any, /) -> Any:
    if device is None:
        return out
    jax, _, _ = jax_modules()
    return jax.device_put(out, device)


def _affine(out: Any, loc: float, scale: float, /) -> Any:
    if scale != 1:
        out = scale * out
    if loc != 0:
        out = loc + out
    return out


def resolve_rng(rng: Any, ns: Any, device: Any, /) -> Any:
    del device
    if isinstance(rng, bool):
        raise TypeError("rng cannot be a bool")
    jax, jax_random, _ = jax_modules()
    if rng is None:
        raise ValueError("JAX does not support rng=None")
    if isinstance(rng, int):
        return jax_random.key(rng)
    if is_jax_array(rng):
        if jax.dtypes.issubdtype(rng.dtype, jax.dtypes.prng_key):
            return rng
        if rng.shape == () and ns.isdtype(rng.dtype, "integral"):
            return jax_random.key(rng)
        if rng.shape == (2,) and rng.dtype == ns.uint32:
            return rng
    raise TypeError(f"Unsupported JAX rng: {type(rng)}")


def bits(rng: Any, s: tuple[int, ...], ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.bits(resolve_rng(rng, ns, device), shape=s, dtype=dtype), device)


def uniform(
    rng: Any, s: tuple[int, ...], low: float, high: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        jr.uniform(resolve_rng(rng, ns, device), shape=s, dtype=dtype, minval=low, maxval=high),
        device,
    )


def integers(
    rng: Any, s: tuple[int, ...], low: int, high: int, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        jr.randint(resolve_rng(rng, ns, device), shape=s, minval=low, maxval=high, dtype=dtype),
        device,
    )


def permutation(rng: Any, n: int, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    out: Any = jr.permutation(resolve_rng(rng, ns, device), n)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, device)


def choice(
    rng: Any,
    n: int,
    s: tuple[int, ...],
    p: Any,
    ns: Any,
    device: Any,
    dtype: Any,
    /,
    *,
    replace: bool,
) -> Any:
    _, jr, _ = jax_modules()
    out: Any = jr.choice(resolve_rng(rng, ns, device), n, shape=s, replace=replace, p=p)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, device)


def categorical(rng: Any, logits: Any, axis: int, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    out: Any = jr.categorical(resolve_rng(rng, ns, device), logits, axis=axis)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, device)


def normal(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        _affine(jr.normal(resolve_rng(rng, ns, device), shape=s, dtype=dtype), loc, scale),
        device,
    )


def exponential(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    out = jr.exponential(resolve_rng(rng, ns, device), shape=s, dtype=dtype)
    return _place(out if scale == 1 else scale * out, device)


def cauchy(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        _affine(jr.cauchy(resolve_rng(rng, ns, device), shape=s, dtype=dtype), loc, scale),
        device,
    )


def lognormal(
    rng: Any, s: tuple[int, ...], mean: float, sigma: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    out = jr.lognormal(resolve_rng(rng, ns, device), sigma, shape=s, dtype=dtype)
    return _place(out if mean == 0 else math.exp(mean) * out, device)


def gumbel(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        _affine(jr.gumbel(resolve_rng(rng, ns, device), shape=s, dtype=dtype), loc, scale),
        device,
    )


def laplace(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        _affine(jr.laplace(resolve_rng(rng, ns, device), shape=s, dtype=dtype), loc, scale),
        device,
    )


def logistic(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(
        _affine(jr.logistic(resolve_rng(rng, ns, device), shape=s, dtype=dtype), loc, scale),
        device,
    )


def rayleigh(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.rayleigh(resolve_rng(rng, ns, device), scale, shape=s, dtype=dtype), device)


def pareto(rng: Any, s: tuple[int, ...], a: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.pareto(resolve_rng(rng, ns, device), a, shape=s, dtype=dtype), device)


def weibull(rng: Any, s: tuple[int, ...], a: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.weibull_min(resolve_rng(rng, ns, device), 1, a, shape=s, dtype=dtype), device)


def gamma(
    rng: Any, s: tuple[int, ...], a: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    out = jr.gamma(resolve_rng(rng, ns, device), a, shape=s, dtype=dtype)
    return _place(out if scale == 1 else scale * out, device)


def beta(
    rng: Any, s: tuple[int, ...], a: float, b: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.beta(resolve_rng(rng, ns, device), a, b, shape=s, dtype=dtype), device)


def chisquare(rng: Any, s: tuple[int, ...], df: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.chisquare(resolve_rng(rng, ns, device), df, shape=s, dtype=dtype), device)


def t(rng: Any, s: tuple[int, ...], df: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.t(resolve_rng(rng, ns, device), df, shape=s, dtype=dtype), device)


def f(
    rng: Any, s: tuple[int, ...], dfnum: float, dfden: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.f(resolve_rng(rng, ns, device), dfnum, dfden, shape=s, dtype=dtype), device)


def dirichlet(rng: Any, s: tuple[int, ...], alpha: Any, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.dirichlet(resolve_rng(rng, ns, device), alpha, shape=s, dtype=dtype), device)


def bernoulli(rng: Any, s: tuple[int, ...], p: float, ns: Any, device: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.bernoulli(resolve_rng(rng, ns, device), p, shape=s), device)


def binomial(
    rng: Any, s: tuple[int, ...], n: int, p: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    jax, jr, _ = jax_modules()
    if ns.isdtype(dtype, "real floating"):
        f_dtype = dtype
    elif ns.iinfo(dtype).bits > 32 and jax.config.jax_enable_x64:
        f_dtype = ns.float64
    else:
        f_dtype = ns.float32
    out: Any = jr.binomial(resolve_rng(rng, ns, device), n, p, shape=s, dtype=f_dtype)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, device)


def geometric(rng: Any, s: tuple[int, ...], p: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.geometric(resolve_rng(rng, ns, device), p, shape=s, dtype=dtype), device)


def poisson(rng: Any, s: tuple[int, ...], lam: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    _, jr, _ = jax_modules()
    return _place(jr.poisson(resolve_rng(rng, ns, device), lam, shape=s, dtype=dtype), device)
