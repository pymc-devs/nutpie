from importlib.util import find_spec

import pytest

if find_spec("flowjax") is None:
    pytest.skip("Skip normalizing flow tests", allow_module_level=True)

import jax
import numpy as np

from nutpie.normalizing_flow import make_sparse_triangular_map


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
def test_training_window_batches():
    """Keep paired rows aligned, including rows dropped from a partial batch."""
    from flowjax.train.train_utils import get_batches, train_val_split

    from nutpie.transform_adapter import _shuffle_and_batch, _train_val_split

    key = jax.random.key(42)
    rows = jax.numpy.arange(17)
    data = (rows[:, None], -rows, rows * 2)
    expected = train_val_split(key, data, val_prop=0.25)
    actual = _train_val_split(key, data, val_prop=0.25)
    # Training has a partial final batch and validation has fewer than 5 rows.
    for original, split in zip(expected, actual, strict=True):
        for epoch_key in jax.random.split(key, 3):
            original = [jax.random.permutation(epoch_key, a) for a in original]
            split, batches = _shuffle_and_batch(epoch_key, split, 5)
            for a, b in zip(original, split, strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(get_batches(original, 5), batches, strict=True):
                np.testing.assert_array_equal(a, b)


@pytest.mark.flow
def test_stop_before_first_training_batch():
    from nutpie.transform_adapter import fit_to_data

    # Four draws round to zero validation rows. Cancelling before the first
    # update should still return without trying to batch that empty split.
    initial = jax.numpy.array(1.0)
    fit, losses, _ = fit_to_data(
        jax.random.key(2),
        initial,
        jax.numpy.arange(4.0),
        show_progress=False,
        should_stop=lambda: True,
    )
    assert fit == initial
    assert losses == {"train": [], "val": []}
