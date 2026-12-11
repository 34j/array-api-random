import math

import numpy as np
import pytest

from array_api_random import (
    bernoulli,
    beta,
    binomial,
    cauchy,
    chisquare,
    default_rng,
    dirichlet,
    exponential,
    f,
    gamma,
    geometric,
    gumbel,
    laplace,
    logistic,
    lognormal,
    normal,
    pareto,
    poisson,
    rayleigh,
    t,
    weibull,
)


@pytest.mark.parametrize(
    "fn",
    [normal, exponential, cauchy, lognormal, gumbel, laplace, logistic, rayleigh],
)
@pytest.mark.parametrize("shape", [(), 5, (2, 3), (0, 3)])
def test_standard_continuous_distributions(xp, device, dtype, fn, shape):
    x1 = fn(42, shape, xp=xp, device=device, dtype=dtype)
    x2 = fn(42, shape, xp=xp, device=device, dtype=dtype)
    expected_shape = (shape,) if isinstance(shape, int) else shape
    assert x1.shape == expected_shape
    assert x1.dtype == dtype
    assert bool(xp.all(xp.isfinite(x1)))
    assert bool(xp.all(x1 == x2))
    if expected_shape == (2, 3):
        x3 = fn(43, shape, xp=xp, device=device, dtype=dtype)
        assert not bool(xp.all(x1 == x3))


@pytest.mark.parametrize(
    ("fn", "kwargs"),
    [
        (pareto, {"a": 3.0}),
        (weibull, {"a": 2.0}),
        (gamma, {"a": 3.0}),
        (beta, {"a": 2.0, "b": 5.0}),
        (chisquare, {"df": 4.0}),
        (t, {"df": 10.0}),
        (f, {"dfnum": 5.0, "dfden": 10.0}),
    ],
)
@pytest.mark.parametrize("shape", [(), 5, (2, 3), (0, 3)])
def test_parameterized_continuous_distributions(xp, device, dtype, fn, kwargs, shape):
    x1 = fn(42, shape, **kwargs, xp=xp, device=device, dtype=dtype)
    x2 = fn(42, shape, **kwargs, xp=xp, device=device, dtype=dtype)
    expected_shape = (shape,) if isinstance(shape, int) else shape
    assert x1.shape == expected_shape
    assert x1.dtype == dtype
    assert bool(xp.all(xp.isfinite(x1)))
    assert bool(xp.all(x1 == x2))


def test_continuous_stats(xp, device, dtype):
    n = 20000

    z = normal(0, n, xp=xp, device=device, dtype=dtype)
    mean_z = float(xp.mean(z))
    assert abs(mean_z) < 0.05
    assert abs(math.sqrt(float(xp.mean((z - mean_z) ** 2))) - 1) < 0.05

    e = exponential(0, n, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(e >= 0))
    assert abs(float(xp.mean(e)) - 1) < 0.05

    c = cauchy(0, n, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(xp.astype(xp.abs(c) <= 1, dtype))) - 0.5) < 0.03

    ln = lognormal(0, n, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(ln > 0))
    assert abs(float(xp.mean(ln)) - math.exp(0.5)) < 0.1

    gb = gumbel(0, n, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(gb)) - 0.5772) < 0.06

    lp = laplace(0, n, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(lp))) < 0.06
    assert abs(float(xp.mean(lp**2)) - 2) < 0.15

    lg = logistic(0, n, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(lg))) < 0.08
    assert abs(float(xp.mean(lg**2)) - math.pi**2 / 3) < 0.25

    rl = rayleigh(0, n, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(rl >= 0))
    assert abs(float(xp.mean(rl)) - math.sqrt(math.pi / 2)) < 0.05

    pr = pareto(0, n, a=3.0, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(pr >= 1))
    assert abs(float(xp.mean(pr)) - 1.5) < 0.08

    wb = weibull(0, n, a=2.0, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(wb >= 0))
    assert abs(float(xp.mean(wb)) - math.sqrt(math.pi) / 2) < 0.05

    gm = gamma(0, n, a=3.0, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(gm > 0))
    assert abs(float(xp.mean(gm)) - 3.0) < 0.1

    bt = beta(0, n, a=2.0, b=5.0, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all((bt >= 0) & (bt <= 1)))
    assert abs(float(xp.mean(bt)) - 2 / 7) < 0.02

    cs = chisquare(0, n, df=4.0, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(cs > 0))
    assert abs(float(xp.mean(cs)) - 4.0) < 0.15

    st = t(0, n, df=10.0, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(st))) < 0.06
    assert abs(float(xp.mean(st**2)) - 1.25) < 0.15

    fv = f(0, n, dfnum=10.0, dfden=20.0, xp=xp, device=device, dtype=dtype)
    assert bool(xp.all(fv > 0))
    assert abs(float(xp.mean(fv)) - 20.0 / 18.0) < 0.08


def test_loc_scale_and_dirichlet(xp, device, dtype):
    n = 10000
    z = normal(0, n, loc=3.0, scale=2.0, xp=xp, device=device, dtype=dtype)
    assert z.dtype == dtype
    assert abs(float(xp.mean(z)) - 3.0) < 0.1

    e = exponential(0, n, scale=2.5, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(e)) - 2.5) < 0.12

    g = gamma(0, n, a=3.0, scale=2.0, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(g)) - 6.0) < 0.25

    ln = lognormal(0, n, mean=1.0, sigma=0.5, xp=xp, device=device, dtype=dtype)
    assert abs(float(xp.mean(ln)) - math.exp(1.0 + 0.125)) < 0.15

    d = dirichlet(
        0,
        (500,),
        alpha=xp.asarray([2.0, 3.0, 5.0], device=device, dtype=dtype),
        xp=xp,
        device=device,
        dtype=dtype,
    )
    assert d.shape == (500, 3)
    assert d.dtype == dtype
    assert bool(xp.all(xp.abs(xp.sum(d, axis=-1) - 1.0) < 1e-4))
    assert abs(float(xp.mean(d[:, 2])) - 0.5) < 0.05


def test_discrete_distributions(xp, device, dtype):
    n = 20000

    assert not bool(xp.any(bernoulli(0, 100, p=0.0, xp=xp, device=device)))
    assert bool(xp.all(bernoulli(0, 100, p=1.0, xp=xp, device=device)))
    b = bernoulli(0, n, p=0.3, xp=xp, device=device)
    assert b.dtype == xp.bool
    assert abs(float(xp.mean(xp.astype(b, dtype))) - 0.3) < 0.03

    bn = binomial(0, n, n=10, p=0.3, xp=xp, device=device, dtype=xp.int32)
    assert bn.dtype == xp.int32
    assert bool(xp.all((bn >= 0) & (bn <= 10)))
    assert abs(float(xp.mean(xp.astype(bn, dtype))) - 3.0) < 0.1

    bn64 = binomial(0, 8, n=10**8, p=0.5, xp=xp, device=device, dtype=xp.int64)
    assert bn64.dtype == xp.int64
    assert bool(xp.all((bn64 > 49_000_000) & (bn64 < 51_000_000)))

    geo = geometric(0, n, p=0.4, xp=xp, device=device, dtype=xp.int32)
    assert geo.dtype == xp.int32
    assert bool(xp.all(geo >= 1))
    assert abs(float(xp.mean(xp.astype(geo, dtype))) - 2.5) < 0.1
    assert bool(xp.all(geometric(0, 10, p=1.0, xp=xp, device=device, dtype=xp.int32) == 1))

    pois = poisson(0, n, lam=4.0, xp=xp, device=device, dtype=xp.int32)
    assert pois.dtype == xp.int32
    assert bool(xp.all(pois >= 0))
    assert abs(float(xp.mean(xp.astype(pois, dtype))) - 4.0) < 0.1


def test_normal_native_rng(xp, device, dtype):
    rng = default_rng(7, xp=xp, device=device)
    x = normal(rng, (2, 3), xp=xp, device=device, dtype=dtype)
    assert x.shape == (2, 3)
    assert x.dtype == dtype
    assert bool(xp.all(xp.isfinite(x)))


def test_normal_float16_numpy():
    x = normal(0, 100, xp=np, device="cpu", dtype=np.float16)
    assert x.shape == (100,)
    assert x.dtype == np.float16
    assert bool(np.all(np.isfinite(np.asarray(x))))
