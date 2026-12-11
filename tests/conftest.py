from typing import Any

import array_api_compat.dask.array as da_compat
import array_api_compat.numpy as np_compat
import array_api_compat.torch as torch_compat
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.fixture(
    params=[
        pytest.param((np_compat, "cpu"), id="numpy-cpu"),
        pytest.param((torch_compat, "cpu"), id="torch-cpu"),
        pytest.param((jnp, jax.devices()[0]), id="jax-cpu"),
        pytest.param((da_compat, "cpu"), id="dask-cpu"),
    ]
)
def _xp_device(request: pytest.FixtureRequest) -> tuple[Any, Any]:
    return request.param


@pytest.fixture
def xp(_xp_device: tuple[Any, Any]) -> Any:
    return _xp_device[0]


@pytest.fixture
def device(_xp_device: tuple[Any, Any]) -> Any:
    return _xp_device[1]


@pytest.fixture(params=["float32", "float64"])
def dtype(request: pytest.FixtureRequest, xp: Any) -> Any:
    return getattr(xp, request.param)


@pytest.fixture(params=["uint8", "uint16", "uint32", "uint64"])
def uint_dtype(request: pytest.FixtureRequest, xp: Any) -> Any:
    return getattr(xp, request.param)
