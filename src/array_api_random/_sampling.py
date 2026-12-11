from types import ModuleType
from typing import Any

from array_api.latest import Array, ArrayNamespace

from ._backends import as_shape, default_float_dtype, lookup


def bits(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample uniform random unsigned integer bits.

    Returns
    -------
    Array
        Random unsigned integer array.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    fn = lookup(xp, "bits")
    if fn is None:
        raise NotImplementedError(f"Unsupported array namespace: {xp}")
    return fn(rng, as_shape(shape), xp, device, dtype)


def uniform(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    low: float = 0.0,
    high: float = 1.0,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample uniformly from $[\\mathrm{low}, \\mathrm{high})$.

    Returns
    -------
    Array
        Uniformly distributed array.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    fn = lookup(xp, "uniform")
    if fn is None:
        raise NotImplementedError(f"Unsupported array namespace: {xp}")
    return fn(rng, as_shape(shape), low, high, xp, device, dtype)


def integers(
    rng: Any,
    /,
    shape: int | tuple[int, ...],
    *,
    low: int,
    high: int,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample uniformly from integers in $[\\mathrm{low}, \\mathrm{high})$.

    Returns
    -------
    Array
        Random integer array.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    fn = lookup(xp, "integers")
    if fn is None:
        raise NotImplementedError(f"Unsupported array namespace: {xp}")
    return fn(rng, as_shape(shape), low, high, xp, device, dtype)


def permutation(
    rng: Any,
    /,
    n: int,
    *,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample a random permutation of $0, \\dots, n - 1$.

    Returns
    -------
    Array
        1-D permuted integer array of length $n$.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    fn = lookup(xp, "permutation")
    if fn is None:
        raise NotImplementedError(f"Unsupported array namespace: {xp}")
    return fn(rng, n, xp, device, dtype)


def choice(
    rng: Any,
    /,
    n: int,
    shape: int | tuple[int, ...],
    *,
    replace: bool = True,
    p: Any = None,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    r"""
    Sample random indices from $0, \\dots, n - 1$.

    Returns
    -------
    Array
        Sampled integer indices.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    fn = lookup(xp, "choice")
    if fn is None:
        raise NotImplementedError(f"Unsupported array namespace: {xp}")
    return fn(rng, n, as_shape(shape), p, xp, device, dtype, replace=replace)


def categorical(
    rng: Any,
    /,
    logits: Any,
    *,
    axis: int = -1,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
    dtype: Any,
) -> Array[Any, Any]:
    """
    Sample category indices from unnormalized log-probabilities.

    Returns
    -------
    Array
        Sampled integer category indices.

    """
    if (fn := lookup(xp, "categorical")) is not None:
        return fn(rng, logits, axis, xp, device, dtype)
    ns: Any = xp
    dev = logits.device if device is None and hasattr(logits, "device") else device
    f_dtype = (
        logits.dtype if ns.isdtype(logits.dtype, "real floating") else default_float_dtype(xp, dev)
    )
    u = uniform(rng, logits.shape, xp=xp, device=dev, dtype=f_dtype)
    u = ns.clip(u, ns.finfo(f_dtype).smallest_normal, None)
    out = ns.argmax(logits - ns.log(-ns.log(u)), axis=axis)
    return out if out.dtype == dtype else ns.astype(out, dtype)
