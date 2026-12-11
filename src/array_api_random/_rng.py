import hashlib
import random
from types import ModuleType
from typing import Any, overload

from array_api.latest import ArrayNamespace
from array_api_compat.common._helpers import is_jax_array

from ._backends import lookup
from ._backends._jax import jax_modules
from ._backends._jax import resolve_rng as _resolve_jax_rng
from ._backends._torch import torch_module

_MASK63 = (1 << 63) - 1


def _is_spawnable_generator(rng: Any, /) -> bool:
    module = type(rng).__module__
    return (
        (module.startswith("numpy.random") and hasattr(rng, "spawn"))
        or module.startswith(("dask.array.random", "cupy.random"))
        or (module.startswith("torch") and type(rng).__name__ == "Generator")
    )


def default_rng(
    rng: Any,
    /,
    *,
    xp: ArrayNamespace[Any, Any, Any] | ModuleType,
    device: Any,
) -> Any:
    """
    Create or pass through a backend-native RNG or key.

    Returns
    -------
    Any
        Backend-native generator or JAX PRNG key.

    Raises
    ------
    NotImplementedError
        If array namespace is unsupported.

    """
    fn = lookup(xp, "default_rng") or lookup(xp, "resolve_rng")
    if fn is None:
        raise NotImplementedError(f"Unsupported array namespace: {xp}")
    return fn(rng, xp, device)


def split(rng: Any, n: int, /) -> tuple[Any, ...]:
    """
    Split an rng seed, key, or generator into independent children.

    Returns
    -------
    tuple
        Tuple of $n$ independent children.

    Raises
    ------
    TypeError
        If rng type is unsupported.
    ValueError
        If n is negative.

    """
    if isinstance(rng, bool):
        raise TypeError("rng cannot be a bool")
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an integer")
    if n < 0:
        raise ValueError("n must be non-negative")

    if rng is None:
        return (None,) * n

    if isinstance(rng, int):
        if n == 0:
            return ()
        buf = hashlib.shake_128(f"split:{rng}".encode()).digest(8 * n)
        return tuple(int.from_bytes(buf[i : i + 8], "little") & _MASK63 for i in range(0, 8 * n, 8))

    if is_jax_array(rng):
        _, jax_random, jnp = jax_modules()
        key = _resolve_jax_rng(rng, jnp, None)
        return () if n == 0 else tuple(jax_random.split(key, n))

    module = type(rng).__module__
    if module.startswith("numpy.random") and hasattr(rng, "spawn"):
        return tuple(rng.spawn(n))

    if module.startswith("dask.array.random"):
        if hasattr(rng, "spawn"):
            return tuple(rng.spawn(n))
        if hasattr(rng._bit_generator, "spawn"):
            return tuple(type(rng)(bg) for bg in rng._bit_generator.spawn(n))
        return tuple(
            type(rng)(type(rng._bit_generator)(seq)) for seq in rng._bit_generator.seed_seq.spawn(n)
        )

    if module.startswith("cupy.random"):
        if n == 0:
            return ()
        seeds = rng.integers(0, 1 << 63, size=n, dtype="uint64").tolist()
        bg_type = type(rng.bit_generator)
        return tuple(type(rng)(bg_type(s)) for s in seeds)

    if module.startswith("torch") and type(rng).__name__ == "Generator":
        if n == 0:
            return ()
        torch = torch_module()
        seeds = torch.randint(
            0, _MASK63, (n,), generator=rng, device=rng.device, dtype=torch.int64
        ).tolist()
        return tuple(torch.Generator(device=rng.device).manual_seed(s) for s in seeds)

    raise TypeError(f"Unsupported rng type: {type(rng)}")


def _update_hash(h: Any, obj: Any, /) -> None:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        h.update(b"B")
        h.update(obj)
        h.update(b";")
    elif isinstance(obj, int):
        h.update(f"I{obj};".encode())
    elif isinstance(obj, str):
        h.update(f"S{obj};".encode())
    elif isinstance(obj, dict):
        h.update(b"D")
        for k, v in obj.items():
            _update_hash(h, k)
            _update_hash(h, v)
        h.update(b";")
    elif isinstance(obj, (tuple, list)):
        h.update(b"L")
        for item in obj:
            _update_hash(h, item)
        h.update(b";")
    elif hasattr(obj, "get") and hasattr(obj, "tobytes"):
        h.update(b"A")
        h.update(obj.get().tobytes())
        h.update(b";")
    elif hasattr(obj, "tobytes"):
        h.update(b"A")
        h.update(obj.tobytes())
        h.update(b";")
    else:
        h.update(f"R{obj!r};".encode())


def _hash_seed(state: Any, data: int, /) -> int:
    h = hashlib.blake2b(digest_size=8)
    _update_hash(h, state)
    h.update(f":{data}".encode())
    return int.from_bytes(h.digest(), "little") & _MASK63


def fold_in(rng: Any, data: int, /) -> Any:
    """
    Mix an integer tag into an rng seed, key, or generator without mutating it.

    Returns
    -------
    Any
        Derived rng seed, key, or generator.

    Raises
    ------
    TypeError
        If rng or data type is unsupported.

    """
    if isinstance(rng, bool):
        raise TypeError("rng cannot be a bool")
    if isinstance(data, bool) or not isinstance(data, int):
        raise TypeError("data must be an integer")

    if rng is None:
        return None

    if isinstance(rng, int):
        return _hash_seed(f"fold_in:{rng}".encode(), data)

    if is_jax_array(rng):
        _, jax_random, jnp = jax_modules()
        key = _resolve_jax_rng(rng, jnp, None)
        return jax_random.fold_in(key, data)

    module = type(rng).__module__
    if module.startswith(("numpy.random", "cupy.random")) and hasattr(rng, "bit_generator"):
        bg = rng.bit_generator
        state = (bg.state, bg.seed_seq.state) if hasattr(bg, "seed_seq") else bg.state
        return type(rng)(type(bg)(_hash_seed(state, data)))

    if module.startswith("dask.array.random"):
        bg = rng._bit_generator
        return type(rng)(type(bg)(_hash_seed((bg.state, bg.seed_seq.state), data)))

    if module.startswith("torch") and type(rng).__name__ == "Generator":
        seed = _hash_seed(rng.get_state().cpu().numpy().tobytes(), data)
        return torch_module().Generator(device=rng.device).manual_seed(seed)

    raise TypeError(f"Unsupported rng type: {type(rng)}")


class RngStream:
    """Stateful stream yielding independent seeds, keys, or generators."""

    __slots__ = ("_kind", "_state")

    def __init__(self, rng: Any, /) -> None:
        """
        Initialize stream from a seed, key, generator, or None.

        Raises
        ------
        TypeError
            If rng type is unsupported.

        """
        if isinstance(rng, bool):
            raise TypeError("rng cannot be a bool")
        if rng is None:
            self._kind = "none"
            self._state: Any = None
            return
        if isinstance(rng, int):
            self._kind = "int"
            self._state = random.Random(rng)  # noqa: S311
            return
        if is_jax_array(rng):
            _, _, jnp = jax_modules()
            self._kind = "jax"
            self._state = _resolve_jax_rng(rng, jnp, None)
            return
        if _is_spawnable_generator(rng):
            self._kind = "spawnable"
            self._state = rng
            return
        raise TypeError(f"Unsupported rng type: {type(rng)}")

    @overload
    def __call__(self, n: None = None, /) -> Any: ...

    @overload
    def __call__(self, n: int, /) -> tuple[Any, ...]: ...

    def __call__(self, n: int | None = None, /) -> Any:
        """
        Return one child when n is None, or a tuple of n children.

        Returns
        -------
        Any
            Single child when n is None, or tuple of $n$ children.

        Raises
        ------
        TypeError
            If n is not an int or None.
        ValueError
            If n is negative.

        """
        if n is None:
            count = 1
        elif isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("n must be an integer")
        elif n < 0:
            raise ValueError("n must be non-negative")
        else:
            count = n

        if self._kind == "int":
            items: tuple[Any, ...] = tuple(self._state.getrandbits(63) for _ in range(count))
        elif self._kind == "jax":
            if count == 0:
                items = ()
            else:
                _, jax_random, _ = jax_modules()
                keys = jax_random.split(self._state, count + 1)
                self._state = keys[0]
                items = tuple(keys[1:])
        else:
            items = split(self._state, count)

        return items[0] if n is None else items
