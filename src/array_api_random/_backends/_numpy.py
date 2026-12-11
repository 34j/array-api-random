from functools import cache
from types import ModuleType
from typing import Any

from array_api_compat.common._helpers import is_numpy_namespace, to_device


@cache
def _is_numpy_cached(ns: ModuleType, /) -> bool:
    return is_numpy_namespace(ns)


def _is_numpy(ns: Any, /) -> bool:
    return _is_numpy_cached(ns) if isinstance(ns, ModuleType) else is_numpy_namespace(ns)


def _place(out: Any, ns: Any, device: Any, /) -> Any:
    if device is None or _is_numpy(ns):
        return out
    return to_device(out, device)


def resolve_rng(rng: Any, ns: Any, device: Any, /) -> Any:
    if isinstance(rng, bool):
        raise TypeError("rng cannot be a bool")
    if _is_numpy(ns) and device not in {None, "cpu"}:
        raise ValueError(f"Unsupported NumPy device: {device!r}")
    if isinstance(rng, ns.random.Generator):
        return rng
    return ns.random.default_rng(rng)


def _float_grid_uniform(gen: Any, s: tuple[int, ...], ns: Any, dtype: Any, /) -> Any:
    eps = float(ns.finfo(dtype).eps)
    n_levels = round(2 / eps)
    return ns.astype(gen.integers(0, n_levels, size=s, dtype=ns.uint64), dtype) * (eps / 2)


def bits(rng: Any, s: tuple[int, ...], ns: Any, device: Any, dtype: Any, /) -> Any:
    gen = resolve_rng(rng, ns, device)
    out = gen.integers(0, ns.iinfo(dtype).max, size=s, dtype=dtype, endpoint=True)
    return _place(out, ns, device)


def uniform(
    rng: Any, s: tuple[int, ...], low: float, high: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    if low == 0 and high == 1:
        out = (
            gen.random(size=s, dtype=dtype)
            if dtype in {ns.float32, ns.float64}
            else _float_grid_uniform(gen, s, ns, dtype)
        )
    elif dtype == ns.float64:
        out = gen.uniform(low, high, size=s)
    else:
        u = (
            gen.random(size=s, dtype=dtype)
            if dtype == ns.float32
            else _float_grid_uniform(gen, s, ns, dtype)
        )
        out = low + (high - low) * u
    return _place(out, ns, device)


def integers(
    rng: Any, s: tuple[int, ...], low: int, high: int, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    return _place(gen.integers(low, high, size=s, dtype=dtype), ns, device)


def permutation(rng: Any, n: int, ns: Any, device: Any, dtype: Any, /) -> Any:
    gen = resolve_rng(rng, ns, device)
    out = gen.permutation(n)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, ns, device)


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
    gen = resolve_rng(rng, ns, device)
    out = gen.choice(n, size=s, replace=replace, p=p)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, ns, device)


def normal(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    if loc == 0 and scale == 1 and dtype in {ns.float32, ns.float64}:
        return _place(gen.standard_normal(size=s, dtype=dtype), ns, device)
    if dtype == ns.float64:
        return _place(gen.normal(loc, scale, size=s), ns, device)
    if dtype == ns.float32:
        out = gen.standard_normal(size=s, dtype=dtype)
        if scale != 1:
            out = scale * out
        if loc != 0:
            out = loc + out
        return _place(out, ns, device)
    return None


def exponential(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    if scale == 1 and dtype in {ns.float32, ns.float64}:
        return _place(gen.standard_exponential(size=s, dtype=dtype), ns, device)
    if dtype == ns.float64:
        return _place(gen.exponential(scale, size=s), ns, device)
    if dtype == ns.float32:
        return _place(scale * gen.standard_exponential(size=s, dtype=dtype), ns, device)
    return None


def gamma(
    rng: Any, s: tuple[int, ...], a: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    if scale == 1 and dtype in {ns.float32, ns.float64}:
        return _place(gen.standard_gamma(a, size=s, dtype=dtype), ns, device)
    if dtype == ns.float64:
        return _place(gen.gamma(a, scale, size=s), ns, device)
    if dtype == ns.float32:
        return _place(scale * gen.standard_gamma(a, size=s, dtype=dtype), ns, device)
    return None


def cauchy(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    out = resolve_rng(rng, ns, device).standard_cauchy(size=s)
    if scale != 1:
        out = scale * out
    if loc != 0:
        out = loc + out
    return _place(out, ns, device)


def lognormal(
    rng: Any, s: tuple[int, ...], mean: float, sigma: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).lognormal(mean, sigma, size=s), ns, device)


def gumbel(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).gumbel(loc, scale, size=s), ns, device)


def laplace(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).laplace(loc, scale, size=s), ns, device)


def logistic(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).logistic(loc, scale, size=s), ns, device)


def rayleigh(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).rayleigh(scale, size=s), ns, device)


def pareto(rng: Any, s: tuple[int, ...], a: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).pareto(a, size=s) + 1, ns, device)


def weibull(rng: Any, s: tuple[int, ...], a: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).weibull(a, size=s), ns, device)


def beta(
    rng: Any, s: tuple[int, ...], a: float, b: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).beta(a, b, size=s), ns, device)


def chisquare(rng: Any, s: tuple[int, ...], df: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).chisquare(df, size=s), ns, device)


def t(rng: Any, s: tuple[int, ...], df: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).standard_t(df, size=s), ns, device)


def f(
    rng: Any, s: tuple[int, ...], dfnum: float, dfden: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    if dtype != ns.float64:
        return None
    return _place(resolve_rng(rng, ns, device).f(dfnum, dfden, size=s), ns, device)


def dirichlet(rng: Any, s: tuple[int, ...], alpha: Any, ns: Any, device: Any, dtype: Any, /) -> Any:
    gen = resolve_rng(rng, ns, device)
    if dtype == ns.float64 and hasattr(gen, "dirichlet"):
        return _place(gen.dirichlet(alpha, size=s), ns, device)
    if dtype in {ns.float32, ns.float64}:
        a = ns.asarray(alpha, dtype=dtype)
        g = gen.standard_gamma(a, size=(*s, a.shape[-1]), dtype=dtype)
        return _place(g / ns.sum(g, axis=-1, keepdims=True), ns, device)
    return None


def binomial(
    rng: Any, s: tuple[int, ...], n: int, p: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    out = resolve_rng(rng, ns, device).binomial(n, p, size=s)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, ns, device)


def geometric(rng: Any, s: tuple[int, ...], p: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    out = resolve_rng(rng, ns, device).geometric(p, size=s)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, ns, device)


def poisson(rng: Any, s: tuple[int, ...], lam: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    out = resolve_rng(rng, ns, device).poisson(lam, size=s)
    if out.dtype != dtype:
        out = ns.astype(out, dtype)
    return _place(out, ns, device)
