from functools import cache
from types import ModuleType
from typing import Any

from array_api_compat.common._helpers import (
    is_cupy_namespace,
    is_dask_namespace,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
)

from . import _cupy, _jax, _numpy, _torch


def as_shape(shape: int | tuple[int, ...], /) -> tuple[int, ...]:
    return (shape,) if isinstance(shape, int) else shape


def _backend_module(xp: Any, /) -> ModuleType | None:
    if is_numpy_namespace(xp) or is_dask_namespace(xp):
        return _numpy
    if is_cupy_namespace(xp):
        return _cupy
    if is_torch_namespace(xp):
        return _torch
    if is_jax_namespace(xp):
        return _jax
    return None


@cache
def _lookup_cached(xp: ModuleType, name: str, /) -> Any:
    mod = _backend_module(xp)
    return None if mod is None else getattr(mod, name, None)


def lookup(xp: Any, name: str, /) -> Any:
    if isinstance(xp, ModuleType):
        return _lookup_cached(xp, name)
    mod = _backend_module(xp)
    return None if mod is None else getattr(mod, name, None)


@cache
def _default_float_cached(xp: ModuleType, device: Any, /) -> Any:
    info_fn = getattr(xp, "__array_namespace_info__", None)
    if info_fn is not None:
        return info_fn().default_dtypes(device=device)["real floating"]
    return xp.float32


def default_float_dtype(xp: Any, device: Any, /) -> Any:
    if isinstance(xp, ModuleType):
        try:
            return _default_float_cached(xp, device)
        except TypeError:
            pass
    info_fn = getattr(xp, "__array_namespace_info__", None)
    if info_fn is not None:
        return info_fn().default_dtypes(device=device)["real floating"]
    return xp.float32
