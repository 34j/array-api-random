import math
from types import ModuleType
from typing import Any

from array_api.latest import Array, ArrayNamespace

from ._backends import as_shape, default_float_dtype, lookup
from ._rng import split
from ._sampling import uniform


def _affine(out: Any, loc: float, scale: float, /) -> Any:
    if scale != 1:
        out = scale * out
    if loc != 0:
        out = loc + out
    return out


def normal(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the normal distribution.

    Returns
    -------
    Array
        Normally distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "normal")) is not None and (
        out := fn(rng, s, loc, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    u: Any = uniform(rng, (2, *s), xp=xp, device=device, dtype=dtype)
    z = ns.sqrt(-2 * ns.log(1 - u[0])) * ns.cos((2 * math.pi) * u[1])
    return _affine(z, loc, scale)


def exponential(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the exponential distribution.

    Returns
    -------
    Array
        Exponentially distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "exponential")) is not None and (
        out := fn(rng, s, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    out = -ns.log(1 - uniform(rng, s, xp=xp, device=device, dtype=dtype))
    return out if scale == 1 else scale * out


def cauchy(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the Cauchy distribution.

    Returns
    -------
    Array
        Cauchy-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "cauchy")) is not None and (
        out := fn(rng, s, loc, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    out = ns.tan(math.pi * (uniform(rng, s, xp=xp, device=device, dtype=dtype) - 0.5))
    return _affine(out, loc, scale)


def lognormal(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    mean: float = 0.0,
    sigma: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the log-normal distribution.

    Returns
    -------
    Array
        Log-normally distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "lognormal")) is not None and (
        out := fn(rng, s, mean, sigma, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    return ns.exp(normal(rng, s, loc=mean, scale=sigma, xp=xp, device=device, dtype=dtype))


def gumbel(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the Gumbel distribution.

    Returns
    -------
    Array
        Gumbel-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "gumbel")) is not None and (
        out := fn(rng, s, loc, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    u = ns.clip(
        uniform(rng, s, xp=xp, device=device, dtype=dtype),
        ns.finfo(dtype).smallest_normal,
        None,
    )
    return _affine(-ns.log(-ns.log(u)), loc, scale)


def laplace(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the Laplace distribution.

    Returns
    -------
    Array
        Laplace-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "laplace")) is not None and (
        out := fn(rng, s, loc, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    v = uniform(rng, s, low=-1.0, high=1.0, xp=xp, device=device, dtype=dtype)
    out = -ns.sign(v) * ns.log(ns.clip(1 - ns.abs(v), ns.finfo(dtype).smallest_normal, None))
    return _affine(out, loc, scale)


def logistic(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the logistic distribution.

    Returns
    -------
    Array
        Logistically distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "logistic")) is not None and (
        out := fn(rng, s, loc, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    u = ns.clip(
        uniform(rng, s, xp=xp, device=device, dtype=dtype),
        ns.finfo(dtype).smallest_normal,
        None,
    )
    return _affine(ns.log(u) - ns.log(1 - u), loc, scale)


def rayleigh(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the Rayleigh distribution.

    Returns
    -------
    Array
        Rayleigh-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "rayleigh")) is not None and (
        out := fn(rng, s, scale, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    out = ns.sqrt(-2 * ns.log(1 - uniform(rng, s, xp=xp, device=device, dtype=dtype)))
    return out if scale == 1 else scale * out


def pareto(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    a: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample from the Type I Pareto distribution on $[1, \\infty)$.

    Returns
    -------
    Array
        Pareto-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "pareto")) is not None and (
        out := fn(rng, s, a, xp, device, dtype)
    ) is not None:
        return out
    return (1 - uniform(rng, s, xp=xp, device=device, dtype=dtype)) ** (-1 / a)


def weibull(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    a: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the Weibull distribution with shape $a$.

    Returns
    -------
    Array
        Weibull-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "weibull")) is not None and (
        out := fn(rng, s, a, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    return (-ns.log(1 - uniform(rng, s, xp=xp, device=device, dtype=dtype))) ** (1 / a)


def gamma(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    a: float,
    scale: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the gamma distribution with shape $a$.

    Returns
    -------
    Array
        Gamma-distributed array.

    Raises
    ------
    NotImplementedError
        If array namespace or dtype is unsupported.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "gamma")) is not None and (
        out := fn(rng, s, a, scale, xp, device, dtype)
    ) is not None:
        return out
    raise NotImplementedError(f"Unsupported array namespace or dtype: {xp}, {dtype}")


def beta(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    a: float,
    b: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the beta distribution with parameters $a$ and $b$.

    Returns
    -------
    Array
        Beta-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "beta")) is not None and (
        out := fn(rng, s, a, b, xp, device, dtype)
    ) is not None:
        return out
    r1, r2 = split(rng, 2)
    g1: Any = gamma(r1, s, a=a, xp=xp, device=device, dtype=dtype)
    g2: Any = gamma(r2, s, a=b, xp=xp, device=device, dtype=dtype)
    return g1 / (g1 + g2)


def chisquare(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    df: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample from the chi-square distribution with $\\mathrm{df}$ degrees of freedom.

    Returns
    -------
    Array
        Chi-square-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "chisquare")) is not None and (
        out := fn(rng, s, df, xp, device, dtype)
    ) is not None:
        return out
    return 2 * gamma(rng, s, a=df / 2, xp=xp, device=device, dtype=dtype)


def t(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    df: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample from Student's $t$-distribution with $\\mathrm{df}$ degrees of freedom.

    Returns
    -------
    Array
        Student-$t$-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "t")) is not None and (
        out := fn(rng, s, df, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    r1, r2 = split(rng, 2)
    z: Any = normal(r1, s, xp=xp, device=device, dtype=dtype)
    v: Any = chisquare(r2, s, df=df, xp=xp, device=device, dtype=dtype)
    return z / ns.sqrt(v / df)


def f(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    dfnum: float,
    dfden: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the $F$-distribution with degrees of freedom `dfnum` and `dfden`.

    Returns
    -------
    Array
        $F$-distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "f")) is not None and (
        out := fn(rng, s, dfnum, dfden, xp, device, dtype)
    ) is not None:
        return out
    r1, r2 = split(rng, 2)
    v1: Any = chisquare(r1, s, df=dfnum, xp=xp, device=device, dtype=dtype)
    v2: Any = chisquare(r2, s, df=dfden, xp=xp, device=device, dtype=dtype)
    return (v1 / dfnum) / (v2 / dfden)


def dirichlet(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    alpha: Any,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the Dirichlet distribution with concentration `alpha`.

    Returns
    -------
    Array
        Dirichlet-distributed array with trailing dimension `len(alpha)`.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "dirichlet")) is not None and (
        out := fn(rng, s, alpha, xp, device, dtype)
    ) is not None:
        return out
    ns: Any = xp
    alphas = [float(a) for a in alpha]
    children = split(rng, len(alphas))
    gs = [
        gamma(c, s, a=a, xp=xp, device=device, dtype=dtype)
        for c, a in zip(children, alphas, strict=True)
    ]
    g = ns.stack(gs, axis=-1)
    return g / ns.sum(g, axis=-1, keepdims=True)


def bernoulli(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    p: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
) -> Array[Any, Any]:
    """
    Sample from the Bernoulli distribution with probability $p$.

    Returns
    -------
    Array
        Boolean array of Bernoulli samples.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "bernoulli")) is not None:
        return fn(rng, s, p, xp, device)
    return uniform(rng, s, xp=xp, device=device, dtype=default_float_dtype(xp, device)) < p


def binomial(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    n: int,
    p: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample from the binomial distribution with $n$ trials and probability $p$.

    Returns
    -------
    Array
        Binomially distributed array.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "binomial")) is not None:
        return fn(rng, s, n, p, xp, device, dtype)
    raise NotImplementedError(f"Unsupported array namespace: {xp}")


def geometric(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    p: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample from the geometric distribution on $\\{1, 2, \\dots\\}$ with probability $p$.

    Returns
    -------
    Array
        Geometrically distributed array.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "geometric")) is not None:
        return fn(rng, s, p, xp, device, dtype)
    ns: Any = xp
    if p == 1:
        return ns.ones(s, device=device, dtype=dtype)
    f_dtype = dtype if ns.isdtype(dtype, "real floating") else default_float_dtype(xp, device)
    u = uniform(rng, s, xp=xp, device=device, dtype=f_dtype)
    return ns.astype(ns.floor(ns.log(1 - u) / math.log(1 - p)) + 1, dtype)


def poisson(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    lam: float,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample from the Poisson distribution with rate $\\lambda$.

    Returns
    -------
    Array
        Poisson-distributed array.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    s = as_shape(shape)
    if (fn := lookup(xp, "poisson")) is not None:
        return fn(rng, s, lam, xp, device, dtype)
    raise NotImplementedError(f"Unsupported array namespace: {xp}")
