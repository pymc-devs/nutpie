import sys

import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

pytestmark = pytest.mark.flow


@pytest.mark.xfail(
    sys.platform == "darwin",
    raises=jax.errors.JaxRuntimeError,
    reason="jaxlib on macOS reports the 0-byte output of an empty jit as OOM",
)
def test_eager_vjp_through_scan():
    """Eager `jax.vjp` through `lax.scan` with a `jnp.where` on the carry: the
    scan partial eval runs the where's known part, DCE'd to a jit with no
    inputs or outputs. Its empty tuple output is a 0-byte allocation, which
    macOS jaxlib (intermittently) fails as "Out of memory allocating 0 bytes".
    Jitting the outer function avoids it."""

    def body(c, _):
        return jnp.where(c >= 0, c, 1 / c) * 2.0, None

    def f(c):
        return jax.lax.scan(body, c, None, length=3)[0]

    for _ in range(20):
        _, pull = jax.vjp(f, jnp.asarray(1.0))
        pull(jnp.asarray(1.0))


def _zero_width_mlp(x):
    """A one-hidden-layer MLP with no hidden units, as for `nn_width=0`."""
    w1 = jnp.ones((0, 3))
    w2 = jnp.ones((1, 0))
    return jnp.sum(w2 @ jnp.tanh(w1 @ x)) + jnp.sum(x**2)


@pytest.mark.parametrize("jit", [False, True])
def test_zero_sized_arrays(jit):
    """Zero-sized intermediates under vjp, eager and jitted. Without an empty
    jit (see above), this checks whether macOS jaxlib copes with zero-size
    buffers themselves."""
    f = jax.jit(_zero_width_mlp) if jit else _zero_width_mlp
    x = jnp.asarray([0.5, -1.0, 2.0])
    for _ in range(20):
        y, pull = jax.vjp(f, x)
        (grad,) = pull(jnp.asarray(1.0))
        assert jnp.allclose(grad, 2 * x)
        assert jnp.allclose(y, jnp.sum(x**2))


def test_zero_sized_arrays_in_scan():
    """Zero-size inputs to a jitted vjp through `lax.scan`, like the
    triangular map's conditioners with `nn_width=0`."""
    w1 = jnp.ones((3, 0, 2))
    w2 = jnp.ones((3, 1, 0))

    def body(c, ws):
        a, b = ws
        h = jnp.tanh(a @ jnp.stack([c, c]))
        return c + jnp.sum(b @ h) + 0.5 * c, None

    # Arguments, not constants, so XLA gets real zero-size input buffers.
    @jax.jit
    def f(c, w1, w2):
        return jax.lax.scan(body, c, (w1, w2))[0]

    for _ in range(20):
        y, pull = jax.vjp(lambda c: f(c, w1, w2), jnp.asarray(1.0))
        (grad,) = pull(jnp.asarray(1.0))
        assert jnp.allclose(y, 1.5**3)
        assert jnp.allclose(grad, 1.5**3)
