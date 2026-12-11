from typing import Any

from ._numpy import (
    _place,
    binomial,
    bits,
    choice,
    geometric,
    integers,
    permutation,
    poisson,
    resolve_rng,
)
from ._numpy import uniform as _numpy_uniform

__all__ = [
    "beta",
    "binomial",
    "bits",
    "cauchy",
    "chisquare",
    "choice",
    "dirichlet",
    "exponential",
    "f",
    "gamma",
    "geometric",
    "gumbel",
    "integers",
    "laplace",
    "logistic",
    "lognormal",
    "normal",
    "pareto",
    "permutation",
    "poisson",
    "rayleigh",
    "resolve_rng",
    "t",
    "uniform",
    "weibull",
]


def uniform(
    rng: Any, s: tuple[int, ...], low: float, high: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if (low == 0 and high == 1) or dtype not in {ns.float32, ns.float64}:
        return _numpy_uniform(rng, s, low, high, ns, device, dtype)
    return _place(resolve_rng(rng, ns, device).uniform(low, high, size=s, dtype=dtype), ns, device)


def normal(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    gen = resolve_rng(rng, ns, device)
    out = (
        gen.standard_normal(size=s, dtype=dtype)
        if loc == 0 and scale == 1
        else gen.normal(loc, scale, size=s, dtype=dtype)
    )
    return _place(out, ns, device)


def exponential(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    gen = resolve_rng(rng, ns, device)
    out = (
        gen.standard_exponential(size=s, dtype=dtype)
        if scale == 1
        else gen.exponential(scale, size=s, dtype=dtype)
    )
    return _place(out, ns, device)


def gamma(
    rng: Any, s: tuple[int, ...], a: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    gen = resolve_rng(rng, ns, device)
    out = (
        gen.standard_gamma(a, size=s, dtype=dtype)
        if scale == 1
        else gen.gamma(a, scale, size=s, dtype=dtype)
    )
    return _place(out, ns, device)


def cauchy(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    out = resolve_rng(rng, ns, device).standard_cauchy(size=s, dtype=dtype)
    if scale != 1:
        out = scale * out
    if loc != 0:
        out = loc + out
    return _place(out, ns, device)


def lognormal(
    rng: Any, s: tuple[int, ...], mean: float, sigma: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(
        resolve_rng(rng, ns, device).lognormal(mean, sigma, size=s, dtype=dtype), ns, device
    )


def gumbel(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).gumbel(loc, scale, size=s, dtype=dtype), ns, device)


def laplace(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).laplace(loc, scale, size=s, dtype=dtype), ns, device)


def logistic(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(
        resolve_rng(rng, ns, device).logistic(loc, scale, size=s, dtype=dtype), ns, device
    )


def rayleigh(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).rayleigh(scale, size=s, dtype=dtype), ns, device)


def pareto(rng: Any, s: tuple[int, ...], a: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).pareto(a, size=s, dtype=dtype) + 1, ns, device)


def weibull(rng: Any, s: tuple[int, ...], a: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).weibull(a, size=s, dtype=dtype), ns, device)


def beta(
    rng: Any, s: tuple[int, ...], a: float, b: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).beta(a, b, size=s, dtype=dtype), ns, device)


def chisquare(rng: Any, s: tuple[int, ...], df: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).chisquare(df, size=s, dtype=dtype), ns, device)


def t(rng: Any, s: tuple[int, ...], df: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).standard_t(df, size=s, dtype=dtype), ns, device)


def f(
    rng: Any, s: tuple[int, ...], dfnum: float, dfden: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).f(dfnum, dfden, size=s, dtype=dtype), ns, device)


def dirichlet(rng: Any, s: tuple[int, ...], alpha: Any, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype not in {ns.float32, ns.float64}:
        return None
    return _place(resolve_rng(rng, ns, device).dirichlet(alpha, size=s, dtype=dtype), ns, device)
