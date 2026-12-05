from importlib.util import find_spec

import pytest

if find_spec("flowjax") is None:
    pytest.skip("Skip normalizing flow tests", allow_module_level=True)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from flowjax import bijections
from jax.flatten_util import ravel_pytree

from nutpie.normalizing_flow import (
    Contract2,
    DipBij,
    Planar,
    make_sparse_triangular_map,
)


def _triangular_map(key, order, blanket, nn_width):
    """A sparse triangular map in `order`, with random conditioners so that
    every allowed dependency is actually there."""
    return make_sparse_triangular_map(
        key,
        len(order),
        order=order,
        sparsity=blanket,
        zero_init=False,
        nn_width=nn_width,
        nn_depth=1,
        activation=jax.nn.gelu,
    )


def _allowed_pairs(order, blanket):
    """(i, j) pairs that the sparsity pattern permits j to influence i."""
    dim = len(order)
    position = np.argsort(order)
    sym_blanket = blanket | blanket.T
    allowed = np.zeros((dim, dim), dtype=bool)
    for i in range(dim):
        for j in range(dim):
            if i != j and sym_blanket[i, j] and position[j] < position[i]:
                allowed[i, j] = True
    return allowed


@pytest.mark.flow
def test_sparse_triangular_round_trip_and_log_det():
    dim = 6
    order = np.array([3, 0, 4, 1, 5, 2])

    rng = np.random.default_rng(0)
    blanket = rng.random((dim, dim)) < 0.3
    np.fill_diagonal(blanket, False)

    bij = _triangular_map(jax.random.key(0), order, blanket, nn_width=8)

    x = jax.random.normal(jax.random.key(1), (dim,))

    y, log_det = bij.transform_and_log_det(x)
    x_rt, inv_log_det = bij.inverse_and_log_det(y)

    np.testing.assert_allclose(x_rt, x, atol=1e-3)
    np.testing.assert_allclose(log_det, -inv_log_det, atol=1e-3)


@pytest.mark.flow
def test_sparse_triangular_respects_sparsity_pattern():
    dim = 6
    order = np.array([3, 0, 4, 1, 5, 2])

    rng = np.random.default_rng(1)
    blanket = rng.random((dim, dim)) < 0.3
    np.fill_diagonal(blanket, False)

    bij = _triangular_map(jax.random.key(2), order, blanket, nn_width=8)

    x = jax.random.normal(jax.random.key(3), (dim,))
    y, log_det = bij.transform_and_log_det(x)

    # The inverse (model -> whitened) reads the actual parent values, so its
    # Jacobian has exactly the sparsity pattern: no other entries, and every
    # allowed dependency is used.
    allowed = _allowed_pairs(order, blanket) | np.eye(dim, dtype=bool)
    inv_jac = np.asarray(jax.jacfwd(lambda y: bij.inverse_and_log_det(y)[0])(y))
    np.testing.assert_array_equal(inv_jac != 0, allowed)

    # The forward map is ancestral, each variable is conditioned on the
    # transformed values of its parents, so it depends on all its ancestors.
    ancestors = allowed.copy()
    for _ in range(dim):
        ancestors |= (ancestors.astype(int) @ ancestors.astype(int)) > 0
    jac = np.asarray(jax.jacfwd(lambda x: bij.transform_and_log_det(x)[0])(x))
    np.testing.assert_array_equal(jac[~ancestors], 0.0)

    sign, logdet_full = np.linalg.slogdet(jac)
    assert sign > 0
    np.testing.assert_allclose(logdet_full, log_det, atol=1e-3)


@pytest.mark.flow
def test_sparse_triangular_empty_blanket_is_elementwise():
    dim = 4
    order = np.arange(dim)
    blanket = np.zeros((dim, dim), dtype=bool)

    bij = _triangular_map(jax.random.key(4), order, blanket, nn_width=4)

    x = jax.random.normal(jax.random.key(5), (dim,))
    jac = np.asarray(jax.jacfwd(lambda x: bij.transform_and_log_det(x)[0])(x))

    np.testing.assert_array_equal(jac[~np.eye(dim, dtype=bool)], 0.0)


@pytest.mark.flow
@pytest.mark.parametrize("b", [-1.0, 0.0, 1.0])
def test_dipbij_inverse_gradient_float32(b):
    # Regression test for https://github.com/pymc-devs/nutpie/issues/361
    bijection = eqx.tree_at(lambda bij: bij.b, DipBij(), jnp.float32(b))
    a = np.tanh(b)
    # One Cardano cube root argument is zero where y = +-sqrt(3 * (1 - a))
    root = np.sqrt(3 * (1 - a))
    y = jnp.asarray(
        [-root, -1.0, 0.0, 1.0, root - 1e-3, root, root + 1e-3, 1.76, 10.0],
        dtype=jnp.float32,
    )

    def inverse(y):
        return bijection.inverse_and_log_det(y)[0]

    x = jax.vmap(inverse)(y)
    grad = jax.vmap(jax.grad(inverse))(y)
    np.testing.assert_allclose(
        jax.vmap(bijection.transform)(x), y, rtol=1e-5, atol=1e-6
    )
    # The derivative of the inverse is 1 / f'(x)
    fprime = 1 - a * (1 - x**2) / (1 + x**2) ** 2
    np.testing.assert_allclose(grad, 1 / fprime, rtol=1e-4)


DIPBIJ_B = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
# rtol and atol for the round trip, and the tolerance for derivatives
DIPBIJ_TOL = {"float32": (2e-5, 2e-5, 1e-4), "float64": (1e-10, 1e-12, 1e-8)}


@pytest.fixture(params=["float32", "float64"])
def float_dtype(request):
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", request.param == "float64")
    try:
        yield jnp.dtype(request.param)
    finally:
        jax.config.update("jax_enable_x64", old)


def _dipbij(b, dtype):
    return eqx.tree_at(lambda bij: bij.b, DipBij(), jnp.asarray(b, dtype=dtype))


def _dipbij_forward(x, b):
    # Written out again on purpose, so expected values don't depend on DipBij
    a = jnp.tanh(b)
    return x - a * x / (1 + x**2)


def _dipbij_points(b, dtype):
    # A dense grid, large values, and points at and next to y = +-sqrt(3 * (1 - a)),
    # where one Cardano cube root argument is zero.
    root = np.sqrt(3 * (1 - np.tanh(b)))
    offsets = np.array([0.0, 1e-6, -1e-6, 1e-4, -1e-4, 1e-2, -1e-2])
    y = np.concatenate(
        [
            np.linspace(-10, 10, 2001),
            [-1e3, -1e2, 1e2, 1e3],
            root + offsets,
            -root + offsets,
        ]
    )
    return jnp.asarray(y, dtype=dtype)


@pytest.mark.flow
@pytest.mark.parametrize("b", DIPBIJ_B)
def test_dipbij_inverse_round_trip(b, float_dtype):
    dtype = float_dtype
    rtol, atol, dtol = DIPBIJ_TOL[dtype.name]
    bijection = _dipbij(b, dtype)
    y = _dipbij_points(b, dtype)

    x, logdet = jax.vmap(bijection.inverse_and_log_det)(y)

    assert x.dtype == dtype
    assert np.isfinite(x).all() and np.isfinite(logdet).all()
    np.testing.assert_allclose(
        jax.vmap(bijection.transform)(x), y, rtol=rtol, atol=atol
    )
    fprime = jax.vmap(jax.grad(_dipbij_forward), in_axes=(0, None))(x, bijection.b)
    np.testing.assert_allclose(logdet, -np.log(fprime), rtol=dtol, atol=dtol)


@pytest.mark.flow
@pytest.mark.parametrize("b", DIPBIJ_B)
def test_dipbij_inverse_gradients(b, float_dtype):
    # Gradients of the inverse and its log-det, with respect to y and to the
    # trained parameter b, checked against derivatives of the forward map.
    dtype = float_dtype
    _, _, dtol = DIPBIJ_TOL[dtype.name]
    b = jnp.asarray(b, dtype=dtype)
    y = _dipbij_points(b, dtype)

    def inverse(b, y):
        return _dipbij(b, dtype).inverse_and_log_det(y)

    def per_point(f, argnums=0):
        return jax.vmap(jax.grad(f, argnums), in_axes=(None, 0))

    x = jax.vmap(inverse, in_axes=(None, 0))(b, y)[0]
    dx_dy = per_point(lambda b, y: inverse(b, y)[0], 1)(b, y)
    dx_db = per_point(lambda b, y: inverse(b, y)[0])(b, y)
    dlogdet_dy = per_point(lambda b, y: inverse(b, y)[1], 1)(b, y)
    dlogdet_db = per_point(lambda b, y: inverse(b, y)[1])(b, y)

    def forward_grad(f, argnums):
        return jax.vmap(jax.grad(f, argnums), in_axes=(0, None))(x, b)

    fprime_fn = jax.grad(_dipbij_forward)
    fprime = forward_grad(_dipbij_forward, 0)
    df_db = forward_grad(_dipbij_forward, 1)
    fsecond = forward_grad(fprime_fn, 0)
    dfprime_db = forward_grad(fprime_fn, 1)

    for grad in [dx_dy, dx_db, dlogdet_dy, dlogdet_db]:
        assert np.isfinite(grad).all()
    # Implicit function theorem on f(x, b) = y, with log-det = -log f'(x, b)
    expected_dx_db = -df_db / fprime
    np.testing.assert_allclose(dx_dy, 1 / fprime, rtol=dtol, atol=dtol)
    np.testing.assert_allclose(dx_db, expected_dx_db, rtol=dtol, atol=dtol)
    np.testing.assert_allclose(dlogdet_dy, -fsecond / fprime**2, rtol=dtol, atol=dtol)
    np.testing.assert_allclose(
        dlogdet_db,
        -(dfprime_db + fsecond * expected_dx_db) / fprime,
        rtol=dtol,
        atol=dtol,
    )


@pytest.mark.flow
@pytest.mark.parametrize("b", [-1.0, 0.0, 1.0])
def test_planar_dipbij_inverse_gradients(b, float_dtype):
    # make_flow uses DipBij inside a Planar layer, whose inverse passes the
    # projection y @ u to DipBij's inverse. Put that projection at and next to
    # +-sqrt(3 * (1 - a)), and check the layer's gradients with respect to y and
    # to every trained parameter against central finite differences.
    dtype = float_dtype
    zero = jnp.zeros((), dtype=dtype)
    # Contract2 with zero parameters is the identity, so DipBij sees y @ u
    inner = bijections.Chain(
        [Contract2(zero, zero, zero, zero, zero), _dipbij(b, dtype)]
    )
    layer = Planar(jax.random.key(0), inner, 3)
    layer = eqx.tree_at(lambda p: p.u, layer, layer.u.astype(dtype))
    params, static = eqx.partition(layer, eqx.is_inexact_array)
    flat, unravel = ravel_pytree(params)

    u = layer.u / jnp.linalg.norm(layer.u)
    other = jnp.cross(u, jnp.asarray([1.0, 0.0, 0.0], dtype=dtype))
    root = np.sqrt(3 * (1 - np.tanh(b)))

    def loss(flat, y):
        x, logdet = eqx.combine(unravel(flat), static).inverse_and_log_det(y)
        return jnp.sum(jnp.sin(x)) + logdet

    for d in [root, root + 1e-3, -root, 0.5]:
        y = d * u + 0.7 * other
        grad_params, grad_y = jax.grad(loss, argnums=(0, 1))(flat, y)
        assert np.isfinite(grad_params).all() and np.isfinite(grad_y).all()
        if dtype != jnp.float64:
            continue
        for arg, grad in [(0, grad_params), (1, grad_y)]:
            args = [flat, y]
            fd = []
            for i in range(args[arg].size):
                step = jnp.zeros_like(args[arg]).at[i].set(1e-6)
                plus, minus = list(args), list(args)
                plus[arg], minus[arg] = args[arg] + step, args[arg] - step
                fd.append((loss(*plus) - loss(*minus)) / 2e-6)
            np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-6)


@pytest.mark.flow
@pytest.mark.parametrize("b", [20.0, 50.0])
def test_dipbij_inverse_saturated_b(b, float_dtype):
    # For large b, tanh(b) rounds to 1, so at y = 0 both Cardano terms are zero.
    # The inverse must still return the root x = 0 there.
    dtype = float_dtype
    bijection = _dipbij(b, dtype)
    y = jnp.asarray([0.0, 1e-3, -1e-3, 0.5, -2.0], dtype=dtype)

    x = jax.vmap(bijection.inverse)(y)

    assert x[0] == 0
    np.testing.assert_allclose(
        jax.vmap(bijection.transform)(x), y, rtol=1e-4, atol=1e-6
    )
