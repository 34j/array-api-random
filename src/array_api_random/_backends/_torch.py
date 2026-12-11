import importlib
import math
from functools import cache
from typing import Any


@cache
def torch_module() -> Any:
    return importlib.import_module("torch")


def resolve_rng(rng: Any, ns: Any, device: Any, /) -> Any:
    if isinstance(rng, bool):
        raise TypeError("rng cannot be a bool")
    if rng is None or isinstance(rng, ns.Generator):
        return rng
    if isinstance(rng, int):
        return ns.Generator(device=device).manual_seed(rng)
    raise TypeError(f"Unsupported PyTorch rng: {type(rng)}")


def default_rng(rng: Any, ns: Any, device: Any, /) -> Any:
    if rng is None:
        gen = ns.Generator(device=device)
        gen.seed()
        return gen
    return resolve_rng(rng, ns, device)


def _rate_dtype(ns: Any, dtype: Any, /) -> Any:
    if ns.isdtype(dtype, "real floating"):
        return dtype
    return ns.float64 if ns.iinfo(dtype).bits > 32 else ns.float32


def bits(rng: Any, s: tuple[int, ...], ns: Any, device: Any, dtype: Any, /) -> Any:
    gen = resolve_rng(rng, ns, device)
    if dtype == ns.uint8:
        return ns.randint(0, 256, s, generator=gen, device=device, dtype=ns.uint8)
    if dtype == ns.uint16:
        return ns.randint(
            -(1 << 15), 1 << 15, s, generator=gen, device=device, dtype=ns.int16
        ).view(ns.uint16)
    if dtype == ns.uint32:
        return ns.randint(
            -(1 << 31), 1 << 31, s, generator=gen, device=device, dtype=ns.int32
        ).view(ns.uint32)
    if dtype == ns.uint64:
        return (
            ns
            .randint(-(1 << 31), 1 << 31, (*s, 2), generator=gen, device=device, dtype=ns.int32)
            .view(ns.uint64)
            .reshape(s)
        )
    itemsize = ns.iinfo(dtype).bits // 8
    return (
        ns
        .randint(0, 256, (*s, itemsize), generator=gen, device=device, dtype=ns.uint8)
        .view(dtype)
        .reshape(s)
    )


def uniform(
    rng: Any, s: tuple[int, ...], low: float, high: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    if low == 0 and high == 1:
        return ns.rand(s, generator=gen, device=device, dtype=dtype)
    return ns.empty(s, device=device, dtype=dtype).uniform_(low, high, generator=gen)


def integers(
    rng: Any, s: tuple[int, ...], low: int, high: int, ns: Any, device: Any, dtype: Any, /
) -> Any:
    return ns.randint(
        low, high, s, generator=resolve_rng(rng, ns, device), device=device, dtype=dtype
    )


def permutation(rng: Any, n: int, ns: Any, device: Any, dtype: Any, /) -> Any:
    return ns.randperm(n, generator=resolve_rng(rng, ns, device), device=device, dtype=dtype)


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
    total = math.prod(s)
    if p is None:
        if replace:
            return ns.randint(0, n, s, generator=gen, device=device, dtype=dtype)
        if total > n:
            raise ValueError("Cannot take a larger sample than population when replace=False")
        return ns.randperm(n, generator=gen, device=device, dtype=dtype)[:total].reshape(s)
    probs = ns.asarray(p, device=device)
    if probs.ndim != 1 or probs.shape[0] != n:
        raise ValueError(f"p must have shape ({n},), got {probs.shape}")
    if not ns.isdtype(probs.dtype, "real floating"):
        probs = ns.astype(probs, ns.float32)
    if total == 0:
        return ns.empty(s, device=device, dtype=dtype)
    out = torch_module().multinomial(probs, total, replacement=replace, generator=gen).reshape(s)
    return out if out.dtype == dtype else ns.astype(out, dtype)


def normal(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    gen = resolve_rng(rng, ns, device)
    if loc == 0 and scale == 1:
        return ns.randn(s, generator=gen, device=device, dtype=dtype)
    return ns.empty(s, device=device, dtype=dtype).normal_(loc, scale, generator=gen)


def exponential(
    rng: Any, s: tuple[int, ...], scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    return ns.empty(s, device=device, dtype=dtype).exponential_(
        1.0 / scale, generator=resolve_rng(rng, ns, device)
    )


def cauchy(
    rng: Any, s: tuple[int, ...], loc: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    return ns.empty(s, device=device, dtype=dtype).cauchy_(
        loc, scale, generator=resolve_rng(rng, ns, device)
    )


def lognormal(
    rng: Any, s: tuple[int, ...], mean: float, sigma: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    return ns.empty(s, device=device, dtype=dtype).log_normal_(
        mean, sigma, generator=resolve_rng(rng, ns, device)
    )


def gamma(
    rng: Any, s: tuple[int, ...], a: float, scale: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    out = torch_module()._standard_gamma(
        ns.full(s, a, device=device, dtype=dtype), generator=resolve_rng(rng, ns, device)
    )
    return out if scale == 1 else scale * out


def dirichlet(rng: Any, s: tuple[int, ...], alpha: Any, ns: Any, device: Any, dtype: Any, /) -> Any:
    a = ns.asarray(alpha, device=device, dtype=dtype)
    a_b = ns.broadcast_to(a, (*s, a.shape[-1]))
    g = torch_module()._standard_gamma(a_b, generator=resolve_rng(rng, ns, device))
    return g / ns.sum(g, axis=-1, keepdims=True)


def bernoulli(rng: Any, s: tuple[int, ...], p: float, ns: Any, device: Any, /) -> Any:
    return ns.empty(s, device=device, dtype=ns.bool).bernoulli_(
        p, generator=resolve_rng(rng, ns, device)
    )


def binomial(
    rng: Any, s: tuple[int, ...], n: int, p: float, ns: Any, device: Any, dtype: Any, /
) -> Any:
    f_dtype = _rate_dtype(ns, dtype)
    out = torch_module().binomial(
        ns.full(s, float(n), device=device, dtype=f_dtype),
        ns.full(s, float(p), device=device, dtype=f_dtype),
        generator=resolve_rng(rng, ns, device),
    )
    return out if out.dtype == dtype else ns.astype(out, dtype)


def geometric(rng: Any, s: tuple[int, ...], p: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    if p == 1:
        return ns.ones(s, device=device, dtype=dtype)
    return ns.empty(s, device=device, dtype=dtype).geometric_(
        p, generator=resolve_rng(rng, ns, device)
    )


def poisson(rng: Any, s: tuple[int, ...], lam: float, ns: Any, device: Any, dtype: Any, /) -> Any:
    f_dtype = _rate_dtype(ns, dtype)
    out = ns.poisson(
        ns.full(s, float(lam), device=device, dtype=f_dtype),
        generator=resolve_rng(rng, ns, device),
    )
    return out if out.dtype == dtype else ns.astype(out, dtype)
