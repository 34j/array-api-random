import jax
import jax.numpy as jnp
import numpy as np
import pytest
from array_api_compat.common._helpers import is_jax_namespace

from array_api_random import (
    RngStream,
    bits,
    categorical,
    choice,
    default_rng,
    fold_in,
    integers,
    normal,
    permutation,
    split,
    uniform,
)


@pytest.mark.parametrize("shape", [(), 5, (2, 3), (0, 3)])
def test_bits_shapes_and_dtypes(xp, device, uint_dtype, shape):
    x1 = bits(42, shape, xp=xp, device=device, dtype=uint_dtype)
    x2 = bits(42, shape, xp=xp, device=device, dtype=uint_dtype)
    expected_shape = (shape,) if isinstance(shape, int) else shape
    assert x1.shape == expected_shape
    assert x1.dtype == uint_dtype
    assert bool(xp.all(x1 == x2))
    if expected_shape == (2, 3):
        x3 = bits(43, shape, xp=xp, device=device, dtype=uint_dtype)
        assert not bool(xp.all(x1 == x3))


def test_default_rng(xp, device, dtype):
    rng = default_rng(42, xp=xp, device=device)
    assert default_rng(rng, xp=xp, device=device) is rng
    x = uniform(rng, (2, 3), xp=xp, device=device, dtype=dtype)
    assert x.shape == (2, 3)
    assert x.dtype == dtype

    if is_jax_namespace(xp):
        with pytest.raises(ValueError, match="rng=None"):
            default_rng(None, xp=xp, device=device)
    else:
        rng_none = default_rng(None, xp=xp, device=device)
        assert rng_none is not None
        children = split(rng_none, 2)
        assert len(children) == 2

    with pytest.raises(TypeError):
        default_rng(True, xp=xp, device=device)


def test_bits_native_rng(xp, device, uint_dtype):
    rng = default_rng(7, xp=xp, device=device)
    x1 = bits(rng, (2, 3), xp=xp, device=device, dtype=uint_dtype)
    x2 = bits(rng, (2, 3), xp=xp, device=device, dtype=uint_dtype)
    assert x1.shape == (2, 3)
    assert x1.dtype == uint_dtype
    if is_jax_namespace(xp):
        assert bool(xp.all(x1 == x2))
        with pytest.raises(ValueError, match="rng=None"):
            bits(None, (2, 3), xp=xp, device=device, dtype=uint_dtype)
    else:
        assert not bool(xp.all(x1 == x2))
        x_none = bits(None, (2, 3), xp=xp, device=device, dtype=uint_dtype)
        assert x_none.shape == (2, 3)
        assert x_none.dtype == uint_dtype


@pytest.mark.parametrize("shape", [(), 5, (2, 3), (0, 3)])
def test_uniform_shapes_and_dtypes(xp, device, dtype, shape):
    x1 = uniform(42, shape, xp=xp, device=device, dtype=dtype)
    x2 = uniform(42, shape, xp=xp, device=device, dtype=dtype)
    expected_shape = (shape,) if isinstance(shape, int) else shape
    assert x1.shape == expected_shape
    assert x1.dtype == dtype
    assert bool(xp.all((x1 >= 0) & (x1 < 1)))
    assert bool(xp.all(x1 == x2))
    if expected_shape == (2, 3):
        x3 = uniform(43, shape, xp=xp, device=device, dtype=dtype)
        assert not bool(xp.all(x1 == x3))


def test_uniform_stats(xp, device, dtype):
    x = uniform(0, 10000, xp=xp, device=device, dtype=dtype)
    mean = float(xp.mean(x))
    var = float(xp.mean((x - mean) ** 2))
    assert abs(mean - 0.5) < 0.03
    assert abs(var - 1 / 12) < 0.02

    y = uniform(0, 10000, low=-2.0, high=4.0, xp=xp, device=device, dtype=dtype)
    assert y.dtype == dtype
    assert bool(xp.all((y >= -2.0) & (y < 4.0)))
    assert abs(float(xp.mean(y)) - 1.0) < 0.15


def test_uniform_float16_numpy():
    x = uniform(0, 100, xp=np, device="cpu", dtype=np.float16)
    assert x.shape == (100,)
    assert x.dtype == np.float16
    arr = np.asarray(x)
    assert bool(np.all((arr >= 0) & (arr < 1)))


@pytest.mark.parametrize("shape", [(), 5, (2, 3), (0, 3)])
def test_integers(xp, device, shape):
    x1 = integers(42, shape, low=3, high=10, xp=xp, device=device, dtype=xp.int32)
    x2 = integers(42, shape, low=3, high=10, xp=xp, device=device, dtype=xp.int32)
    expected_shape = (shape,) if isinstance(shape, int) else shape
    assert x1.shape == expected_shape
    assert x1.dtype == xp.int32
    assert bool(xp.all((x1 >= 3) & (x1 < 10)))
    assert bool(xp.all(x1 == x2))
    if expected_shape == (2, 3):
        x3 = integers(43, shape, low=3, high=10, xp=xp, device=device, dtype=xp.int32)
        assert not bool(xp.all(x1 == x3))


@pytest.mark.parametrize("n", [0, 1, 10])
def test_permutation(xp, device, n):
    p1 = permutation(42, n, xp=xp, device=device, dtype=xp.int32)
    p2 = permutation(42, n, xp=xp, device=device, dtype=xp.int32)
    assert p1.shape == (n,)
    assert p1.dtype == xp.int32
    assert bool(xp.all(p1 == p2))
    expected = xp.arange(n, device=device, dtype=xp.int32)
    assert bool(xp.all(xp.sort(p1) == expected))


def test_choice(xp, device, dtype):
    c1 = choice(42, 10, (2, 3), replace=True, xp=xp, device=device, dtype=xp.int32)
    assert c1.shape == (2, 3)
    assert c1.dtype == xp.int32
    assert bool(xp.all((c1 >= 0) & (c1 < 10)))

    c2 = choice(42, 10, 6, replace=False, xp=xp, device=device, dtype=xp.int32)
    assert c2.shape == (6,)
    assert len(set(np.asarray(c2).tolist())) == 6

    p = xp.asarray([0.1, 0.2, 0.7], device=device, dtype=dtype)
    c3 = choice(42, 3, 2000, replace=True, p=p, xp=xp, device=device, dtype=xp.int32)
    assert c3.shape == (2000,)
    assert abs(float(xp.mean(xp.astype(c3 == 2, dtype))) - 0.7) < 0.05


def test_categorical(xp, device, dtype):
    logits = xp.asarray([[0.0, 2.0, -2.0]] * 500, device=device, dtype=dtype)
    c = categorical(42, logits, axis=-1, xp=xp, device=device, dtype=xp.int32)
    assert c.shape == (500,)
    assert c.dtype == xp.int32
    assert bool(xp.all((c >= 0) & (c < 3)))
    assert float(xp.mean(xp.astype(c == 1, dtype))) > 0.75


def test_fold_in(xp, device, dtype):
    r1 = fold_in(42, 1)
    r2 = fold_in(42, 2)
    assert r1 == fold_in(42, 1)
    assert r1 != r2
    a = uniform(r1, (2, 3), xp=xp, device=device, dtype=dtype)
    b = uniform(r2, (2, 3), xp=xp, device=device, dtype=dtype)
    assert not bool(xp.all(a == b))

    native = default_rng(42, xp=xp, device=device)
    na1 = uniform(fold_in(native, 1), (2, 3), xp=xp, device=device, dtype=dtype)
    na2 = uniform(fold_in(native, 1), (2, 3), xp=xp, device=device, dtype=dtype)
    nb = uniform(fold_in(native, 2), (2, 3), xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(na1 == na2))
    assert not bool(xp.all(na1 == nb))

    ref = uniform(default_rng(42, xp=xp, device=device), (2, 3), xp=xp, device=device, dtype=dtype)
    after = uniform(native, (2, 3), xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(ref == after))

    if not is_jax_namespace(xp):
        na3 = uniform(fold_in(native, 1), (2, 3), xp=xp, device=device, dtype=dtype)
        assert not bool(xp.all(na1 == na3))

    assert fold_in(None, 1) is None


def test_fold_in_mt19937_printoptions():
    gen = np.random.Generator(np.random.MT19937(0))
    ref = uniform(fold_in(gen, 7), (4,), xp=np, device="cpu", dtype=np.float64)
    with np.printoptions(threshold=5):
        out = uniform(fold_in(gen, 7), (4,), xp=np, device="cpu", dtype=np.float64)
    assert bool(np.all(np.asarray(ref) == np.asarray(out)))


def test_choice_validation(xp, device, dtype):
    p_bad = xp.asarray([0.5, 0.5], device=device, dtype=dtype)
    with pytest.raises(ValueError, match=r"."):
        np.asarray(choice(0, 3, 2, replace=True, p=p_bad, xp=xp, device=device, dtype=xp.int32))
    with pytest.raises(ValueError, match=r"."):
        np.asarray(choice(0, 3, 5, replace=False, xp=xp, device=device, dtype=xp.int32))


@pytest.mark.parametrize("n", [0, 2, 3])
def test_split(xp, device, dtype, n):
    int_children = split(42, n)
    assert isinstance(int_children, tuple)
    assert len(int_children) == n
    if n >= 2:
        a = uniform(int_children[0], (2, 3), xp=xp, device=device, dtype=dtype)
        b = uniform(int_children[1], (2, 3), xp=xp, device=device, dtype=dtype)
        assert not bool(xp.all(a == b))

    native_children = split(default_rng(42, xp=xp, device=device), n)
    assert isinstance(native_children, tuple)
    assert len(native_children) == n
    if n >= 2:
        a = uniform(native_children[0], (2, 3), xp=xp, device=device, dtype=dtype)
        b = uniform(native_children[1], (2, 3), xp=xp, device=device, dtype=dtype)
        assert not bool(xp.all(a == b))

    assert split(None, n) == (None,) * n


def test_rng_stream(xp, device, dtype):
    seeds = [42, default_rng(42, xp=xp, device=device)]
    if not is_jax_namespace(xp):
        seeds.append(None)

    for seed in seeds:
        stream = RngStream(seed)
        assert stream(0) == ()
        one = stream(1)
        assert isinstance(one, tuple)
        assert len(one) == 1
        many = stream(3)
        assert isinstance(many, tuple)
        assert len(many) == 3

        s1 = stream()
        s2 = stream()
        assert not isinstance(s1, tuple)
        assert not isinstance(s2, tuple)
        x1 = uniform(s1, (2, 3), xp=xp, device=device, dtype=dtype)
        x2 = uniform(s2, (2, 3), xp=xp, device=device, dtype=dtype)
        assert not bool(xp.all(x1 == x2))


def test_jax_jit():
    compile_count = 0

    @jax.jit
    def sample_from_seed(seed):
        nonlocal compile_count
        compile_count += 1
        return (
            bits(seed, (2,), xp=jnp, device=None, dtype=jnp.uint32),
            uniform(seed, (2,), xp=jnp, device=None, dtype=jnp.float32),
            normal(seed, (2,), xp=jnp, device=None, dtype=jnp.float32),
        )

    stream_int = RngStream(0)
    b1, u1, n1 = sample_from_seed(stream_int())
    b2, u2, n2 = sample_from_seed(stream_int())
    assert compile_count == 1
    assert not bool(jnp.all(b1 == b2))
    assert not bool(jnp.all(u1 == u2))
    assert not bool(jnp.all(n1 == n2))

    @jax.jit
    def sample_stream_in_jit(key):
        local_stream = RngStream(key)
        k1, k2 = split(local_stream(), 2)
        return (
            uniform(k1, (2, 3), xp=jnp, device=None, dtype=jnp.float32),
            uniform(k2, (2, 3), xp=jnp, device=None, dtype=jnp.float32),
            uniform(local_stream(), (2, 3), xp=jnp, device=None, dtype=jnp.float32),
        )

    stream_key = RngStream(jax.random.key(0))
    x1, x2, x3 = sample_stream_in_jit(stream_key())
    assert not bool(jnp.all(x1 == x2))
    assert not bool(jnp.all(x1 == x3))

    y1, _, _ = sample_stream_in_jit(jnp.asarray(5))
    assert y1.shape == (2, 3)


def test_invalid_inputs(xp, device, dtype):
    with pytest.raises(TypeError):
        bits(True, (2,), xp=xp, device=device, dtype=xp.uint32)
    with pytest.raises(TypeError):
        uniform(False, (2,), xp=xp, device=device, dtype=dtype)
    with pytest.raises(TypeError):
        split(True, 2)
    with pytest.raises(TypeError):
        RngStream(True)
    with pytest.raises(TypeError):
        RngStream("invalid")
    with pytest.raises(ValueError, match="non-negative"):
        split(0, -1)
    with pytest.raises(TypeError):
        split(0, True)
    stream = RngStream(0)
    with pytest.raises(ValueError, match="non-negative"):
        stream(-1)
    with pytest.raises(TypeError):
        stream(True)
