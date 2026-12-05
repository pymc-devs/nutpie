import time
from importlib.util import find_spec

import pytest

if find_spec("pymc") is None:
    pytest.skip("Skip pymc tests", allow_module_level=True)

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.raise_op import CheckAndRaise

import nutpie
import nutpie.compile_pymc

needs_llvm = pytest.mark.skipif(
    find_spec("pytensor_llvm") is None, reason="pytensor_llvm is not installed"
)

parameterize_backends = pytest.mark.parametrize(
    "backend, gradient_backend",
    [
        ("numba", None),
        pytest.param("llvm", None, marks=needs_llvm),
        ("jax", "pytensor"),
        ("jax", "jax"),
    ],
)


@pytest.mark.pymc
@parameterize_backends
def test_pymc_model(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_progress_callback(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )

    received = []

    def callback(chains):
        received.append(chains)

    nutpie.sample(
        compiled,
        chains=2,
        progress_bar=False,
        progress_callback=callback,
    )

    assert len(received) > 0
    chains = received[-1]
    assert len(chains) == 2
    chain = chains[0]
    assert chain.total_draws > 0
    assert chain.finished_draws == chain.total_draws
    assert isinstance(chain.step_size, float)
    assert isinstance(chain.divergent_draws, list)


@pytest.mark.pymc
@parameterize_backends
def test_name_x(backend, gradient_backend):
    with pm.Model() as model:
        x = pm.Data("x", 1.0)
        a = pm.Normal("a", mu=x)
        pm.Deterministic("z", x * a)

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend, freeze_model=False
    )
    trace = nutpie.sample(compiled, chains=1)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
def test_order_shared():
    a_val = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    with pm.Model() as model:
        a = pm.Data("a", np.copy(a_val, order="C"))
        b = pm.Normal("b", shape=(2, 5))
        pm.Deterministic("c", (a[:, None, :] * b[:, :, None]).sum(-1))

    compiled = nutpie.compile_pymc_model(model, backend="numba")
    trace = nutpie.sample(compiled)
    np.testing.assert_allclose(
        (
            trace.posterior.b.values[:, :, :, :, None] * a_val[None, None, :, None, :]
        ).sum(-1),
        trace.posterior.c.values,
    )

    with pm.Model() as model:
        a = pm.Data("a", np.copy(a_val, order="F"))
        b = pm.Normal("b", shape=(2, 5))
        pm.Deterministic("c", (a[:, None, :] * b[:, :, None]).sum(-1))

    compiled = nutpie.compile_pymc_model(model, backend="numba")
    trace = nutpie.sample(compiled)
    np.testing.assert_allclose(
        (
            trace.posterior.b.values[:, :, :, :, None] * a_val[None, None, :, None, :]
        ).sum(-1),
        trace.posterior.c.values,
    )


@pytest.mark.pymc
@parameterize_backends
def test_low_rank(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1, adaptation="low_rank")

    assert "mass_matrix_eigvals" not in trace.sample_stats
    trace = nutpie.sample(
        compiled, chains=1, adaptation="low_rank", store_mass_matrix=True
    )
    assert "mass_matrix_eigvals" in trace.sample_stats


@pytest.mark.pymc
@parameterize_backends
def test_low_rank_half_normal(backend, gradient_backend):
    with pm.Model() as model:
        pm.HalfNormal("a", shape=(13, 3))
        pm.HalfNormal("b", shape=())
        pm.HalfNormal("c", shape=(5,))

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1, adaptation="low_rank")
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_deprecated_low_rank_modified_mass_matrix(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    with pytest.warns(FutureWarning, match="low_rank_modified_mass_matrix"):
        trace = nutpie.sample(compiled, chains=1, low_rank_modified_mass_matrix=True)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_deprecated_use_grad_based_mass_matrix(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    with pytest.warns(FutureWarning, match="use_grad_based_mass_matrix"):
        trace = nutpie.sample(compiled, chains=1, use_grad_based_mass_matrix=False)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_zero_size(backend, gradient_backend):
    import pytensor.tensor as pt

    with pm.Model() as model:
        a = pm.Normal("a", shape=(0, 0, 10))
        pm.Deterministic("b", pt.exp(a))

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1, draws=17, tune=100)
    assert trace.posterior.a.shape == (1, 17, 0, 0, 10)
    assert trace.posterior.b.shape == (1, 17, 0, 0, 10)


@pytest.mark.pymc
@parameterize_backends
def test_pymc_model_float32(backend, gradient_backend):
    import pytensor

    with pytensor.config.change_flags(floatX="float32"):
        with pm.Model() as model:
            pm.Normal("a")

        compiled = nutpie.compile_pymc_model(
            model, backend=backend, gradient_backend=gradient_backend
        )
        trace = nutpie.sample(compiled, chains=1)
        trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_pymc_model_no_prior(backend, gradient_backend):
    with pm.Model() as model:
        a = pm.Flat("a")
        pm.Normal("b", mu=a, observed=0.0)

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_blocking(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    sampler = nutpie.sample(compiled, chains=1, blocking=False)
    trace = sampler.wait()
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
@pytest.mark.timeout(20)
def test_wait_timeout(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a", shape=100_000)
    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    start = time.time()
    sampler = nutpie.sample(compiled, chains=1, blocking=False)
    with pytest.raises(TimeoutError):
        sampler.wait(timeout=0.1)
    sampler.cancel()
    assert start - time.time() < 5


@pytest.mark.pymc
@parameterize_backends
@pytest.mark.timeout(20)
def test_pause(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a", shape=10_000)
    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    start = time.time()
    sampler = nutpie.sample(compiled, chains=1, blocking=False)
    sampler.pause()
    sampler.resume()
    sampler.cancel()
    assert start - time.time() < 5


@pytest.mark.pymc
@parameterize_backends
@pytest.mark.timeout(20)
def test_abort(backend, gradient_backend):
    with pm.Model() as model:
        pm.Normal("a", shape=10_000)
    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    start = time.time()
    sampler = nutpie.sample(compiled, chains=1, blocking=False)
    sampler.pause()
    sampler.resume()
    sampler.abort()
    assert start - time.time() < 5


@pytest.mark.pymc
@parameterize_backends
def test_pymc_model_with_coordinate(backend, gradient_backend):
    with pm.Model() as model:
        model.add_coord("foo", length=5)
        pm.Normal("a", dims="foo")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_pymc_model_store_extra(backend, gradient_backend):
    with pm.Model() as model:
        model.add_coord("foo", length=5)
        model.add_coord("bar", length=4)
        pm.Normal("a", dims="foo")
        pm.HalfNormal("b", sigma=1.0, dims="foo")
        pm.ZeroSumNormal("c", sigma=1.0, dims="foo")
        pm.Dirichlet("d", a=np.ones(4), dims="bar")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(
        compiled,
        chains=1,
        store_mass_matrix=True,
        store_divergences=True,
        store_unconstrained=True,
        store_gradient=True,
    )
    trace.posterior.a  # noqa: B018
    trace.posterior.b  # noqa: B018
    trace.posterior.c  # noqa: B018
    trace.posterior.d  # noqa: B018
    assert trace.posterior.c.dims == ("chain", "draw", "foo")
    assert trace.posterior.d.dims == ("chain", "draw", "bar")
    assert trace.unconstrained_posterior.b_log__.dims == ("chain", "draw", "foo")
    # ZeroSumNormal's unconstrained value has one fewer element along the
    # zero-sum axis, so it should NOT inherit the "foo" dim.
    assert trace.unconstrained_posterior.c_zerosum__.dims != (
        "chain",
        "draw",
        "foo",
    )
    # Dirichlet's simplex transform reduces dimensionality by one, so it
    # should NOT inherit the "bar" dim.
    assert trace.unconstrained_posterior.d_simplex__.dims != (
        "chain",
        "draw",
        "bar",
    )
    _ = trace.sample_stats.unconstrained_draw
    _ = trace.sample_stats.gradient
    _ = trace.sample_stats.divergence_start
    _ = trace.sample_stats.mass_matrix_inv


@pytest.mark.pymc
@parameterize_backends
def test_trafo(backend, gradient_backend):
    with pm.Model() as model:
        pm.Uniform("a")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1)
    trace.posterior.a  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_det(backend, gradient_backend):
    with pm.Model() as model:
        a = pm.Uniform("a", shape=2)
        pm.Deterministic("b", 2 * a)

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1)
    assert trace.posterior.a.shape[-1] == 2
    assert trace.posterior.b.shape[-1] == 2


@pytest.mark.pymc
@parameterize_backends
def test_non_identifier_names(backend, gradient_backend):
    with pm.Model() as model:
        a = pm.Uniform("a::b", shape=2)
        with pm.Model("foo"):
            c = pm.Data("c", np.array([2.0, 3.0]))
            pm.Deterministic("b", c * a)

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    trace = nutpie.sample(compiled, chains=1)
    assert trace.posterior["a::b"].shape[-1] == 2
    assert trace.posterior["foo::b"].shape[-1] == 2


@pytest.mark.pymc
@parameterize_backends
def test_pymc_model_shared(backend, gradient_backend):
    with pm.Model() as model:
        mu = pm.Data("mu", -0.1)
        sigma = pm.Data("sigma", np.ones(3))
        pm.Normal("a", mu=mu, sigma=sigma, shape=3)

    compiled = nutpie.compile_pymc_model(
        model,
        backend=backend,
        gradient_backend=gradient_backend,
        freeze_model=False,
    )
    trace = nutpie.sample(compiled, chains=1, seed=1)
    np.testing.assert_allclose(trace.posterior.a.mean().values, -0.1, atol=0.05)

    compiled2 = compiled.with_data(mu=10.0, sigma=3 * np.ones(3))
    trace2 = nutpie.sample(compiled2, chains=1, seed=1)
    np.testing.assert_allclose(trace2.posterior.a.mean().values, 10.0, atol=0.5)

    compiled3 = compiled.with_data(mu=0.5, sigma=3 * np.ones(4))
    with pytest.raises(RuntimeError):
        nutpie.sample(compiled3, chains=1)


@pytest.mark.pymc
@parameterize_backends
def test_pymc_var_names(backend, gradient_backend):
    with pm.Model() as model:
        mu = pm.Data("mu", -0.1)
        sigma = pm.Data("sigma", np.ones(3))
        a = pm.Normal("a", mu=mu, sigma=sigma, shape=3)

        b = pm.Deterministic("b", mu * a)
        pm.Deterministic("c", mu * b)

    compiled = nutpie.compile_pymc_model(
        model,
        backend=backend,
        gradient_backend=gradient_backend,
        var_names=None,
    )
    trace = nutpie.sample(compiled, chains=1, seed=1)

    # Check that variables are stored
    assert hasattr(trace.posterior, "b")
    assert hasattr(trace.posterior, "c")

    compiled = nutpie.compile_pymc_model(
        model,
        backend=backend,
        gradient_backend=gradient_backend,
        var_names=[],
    )
    trace = nutpie.sample(compiled, chains=1, seed=1)

    # Check that variables are stored
    assert not hasattr(trace.posterior, "b")
    assert not hasattr(trace.posterior, "c")

    compiled = nutpie.compile_pymc_model(
        model,
        backend=backend,
        gradient_backend=gradient_backend,
        var_names=["b"],
    )
    trace = nutpie.sample(compiled, chains=1, seed=1)

    # Check that variables are stored
    assert hasattr(trace.posterior, "b")
    assert not hasattr(trace.posterior, "c")


# The Fisher divergence to N(0, I) of the best diagonal affine map for two
# independent HalfNormal(1), on the log scale the sampler sees: there
# q(u) ∝ exp(u - e^{2u} / 2) with score 1 - e^{2u}, and minimizing
# E[((u - m) / s + s (1 - e^{2u}))^2] over m, s by quadrature gives 1.1416 per
# dimension.
BEST_AFFINE_FISHER_HALFNORMAL_2D = 2 * 1.1416


@pytest.mark.pymc
@pytest.mark.flow
def test_normalizing_flow():
    with pm.Model() as model:
        pm.HalfNormal("x", shape=2)

    compiled = nutpie.compile_pymc_model(
        model, backend="jax", gradient_backend="jax"
    ).with_transform_adapt()
    trace = nutpie.sample(
        compiled,
        chains=1,
        adaptation="flow",
        seed=1,
        draws=500,
    )

    # The flow must not bias the draws: E[x] = sqrt(2 / pi) and E[x^2] = 1,
    # each within 4 MCSE (the true sd over the root of the ESS).
    x = trace.posterior.x
    for label, values, expected, sd in [
        ("x", x, np.sqrt(2 / np.pi), np.sqrt(1 - 2 / np.pi)),
        ("x^2", x**2, 1.0, np.sqrt(2.0)),
    ]:
        ess = az.ess(values.to_dataset(name="stat"), method="mean").stat
        z = (values.mean(("chain", "draw")) - expected) / (sd / np.sqrt(ess))
        assert (abs(z) < 4).all(), f"{label}: z-scores {z.values}"

    # And it must beat every diagonal affine map by a wide margin.
    fisher = float(trace.sample_stats.fisher_distance.mean())
    assert fisher < 0.1 * BEST_AFFINE_FISHER_HALFNORMAL_2D


@pytest.mark.pymc
@pytest.mark.flow
def test_transform_adapt_errors_are_early(monkeypatch):
    with pm.Model() as model:
        pm.Normal("x", shape=2)
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")

    # Invalid options raise when they are set, not when the chains start
    with pytest.raises(TypeError, match="not_an_option"):
        compiled.with_transform_adapt(not_an_option=1)
    with pytest.raises(ValueError, match="refit_diag"):
        compiled.with_transform_adapt(rust_flow=False, refit_diag=True)

    # A missing dependency of the sparsity detection is not hidden behind
    # the generic detection error
    def missing(self, **kwargs):
        raise ImportError("asdex is missing")

    monkeypatch.setattr(type(compiled), "_detect_hessian_sparsity", missing)
    with pytest.raises(ImportError, match="asdex is missing"):
        nutpie.sample(compiled, adaptation="flow", chains=1, tune=10, draws=10)


@pytest.mark.pymc
@pytest.mark.parametrize(
    ("backend", "gradient_backend"),
    [
        ("numba", None),
        pytest.param(
            "jax",
            "pytensor",
            marks=pytest.mark.xfail(
                reason="https://github.com/pymc-devs/pytensor/issues/853"
            ),
        ),
        pytest.param(
            "jax",
            "jax",
            marks=pytest.mark.xfail(
                reason="https://github.com/pymc-devs/pytensor/issues/853"
            ),
        ),
    ],
)
def test_missing(backend, gradient_backend):
    with pm.Model(coords={"obs": range(4)}) as model:
        mu = pm.Normal("mu")
        y = pm.Normal("y", mu, observed=[0, -1, 1, np.nan], dims="obs")
        pm.Deterministic("y2", 2 * y, dims="obs")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    tr = nutpie.sample(compiled, chains=1, seed=1)
    assert hasattr(tr.posterior, "y_unobserved")


@pytest.mark.pymc
@pytest.mark.array_compare(rtol=1e-3, filename="test_deterministic_sampling_pymc.txt")
def test_deterministic_sampling_numba():
    with pm.Model() as model:
        pm.HalfNormal("a")

    compiled = nutpie.compile_pymc_model(model, backend="numba")

    def draws():
        trace = nutpie.sample(compiled, chains=2, seed=123, draws=100, tune=100)
        return trace.posterior.a.values

    # Rewrites in other pymc/pytensor versions change the log density in the
    # last digits, and the chains drift apart. On one setup the draws must be
    # identical.
    first = draws()
    np.testing.assert_array_equal(draws(), first)

    # Only the first draws are compared with the reference.
    return first[:, :3].ravel()


@pytest.mark.pymc
@pytest.mark.array_compare(rtol=1e-3, filename="test_deterministic_sampling_pymc.txt")
def test_deterministic_sampling_jax():
    with pm.Model() as model:
        pm.HalfNormal("a")

    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")

    def draws():
        trace = nutpie.sample(compiled, chains=2, seed=123, draws=100, tune=100)
        return trace.posterior.a.values

    # XLA compiles for the host CPU, so the log density differs in the last
    # digits between machines and jax versions, and the chains drift apart.
    # On one machine the draws must be identical.
    first = draws()
    np.testing.assert_array_equal(draws(), first)

    # Only the first draws are compared with the reference.
    return first[:, :3].ravel()


@pytest.mark.pymc
def test_zarr_store(tmp_path):
    coords = {
        "a": np.arange(2).astype("f"),
        "b": pd.date_range("2023-01-01", periods=1),
        "c": ["x", "y", "z", ""],
        "d": [0],
        "e": pd.factorize(pd.Index(["foo"]))[1],
        "f": np.arange(2).astype("d"),
        "g": pd.date_range("2023-01-01", periods=0),
    }
    with pm.Model(coords=coords) as model:
        pm.HalfNormal("x")
        pm.Normal("y", dims=("a", "b", "c", "d", "e", "f"))
        pm.Normal("z", dims="g")

    compiled = nutpie.compile_pymc_model(model, backend="numba")

    path = tmp_path / "trace.zarr"
    path.mkdir()
    store = nutpie.zarr_store.LocalStore(str(path))
    trace = nutpie.sample(
        compiled, chains=2, seed=123, draws=100, tune=100, zarr_store=store
    )
    _ = trace.load().posterior.x

    assert trace.posterior.coords["a"].dtype == np.float32
    # pandas 3.0 changes datetime64 precision
    assert trace.posterior.coords["b"].dtype.name in [
        "datetime64[ns]",
        "datetime64[us]",
    ]
    assert trace.posterior.coords["b"].values[0] == np.datetime64("2023-01-01")
    assert list(trace.posterior.coords["c"]) == ["x", "y", "z", ""]
    assert list(trace.posterior.coords["d"]) == [0]
    assert list(trace.posterior.coords["e"]) == ["foo"]
    assert trace.posterior.coords["f"].dtype == np.float64

    trace = nutpie.sample(compiled, chains=2, seed=1234, draws=50, tune=50)
    assert trace.posterior.coords["a"].dtype == np.float32
    # pandas 3.0 changes datetime64 precision
    assert trace.posterior.coords["b"].dtype.name in [
        "datetime64[ns]",
        "datetime64[us]",
    ]
    assert trace.posterior.coords["b"].values[0] == np.datetime64("2023-01-01")
    assert list(trace.posterior.coords["c"]) == ["x", "y", "z", ""]
    assert list(trace.posterior.coords["d"]) == [0]
    assert list(trace.posterior.coords["e"]) == ["foo"]
    assert trace.posterior.coords["f"].dtype == np.float64
    assert trace.posterior.coords["g"].shape == (0,)


@pytest.fixture
def tmp_path():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdirname:
        yield Path(tmpdirname)


@pytest.mark.pymc
@parameterize_backends
def test_dims_model(backend, gradient_backend):
    import pymc.dims as pmd

    coords = {"a": range(3), "b": range(5)}
    with pm.Model(coords=coords) as model:
        print(model.dim_lengths)
        zero_sum = pmd.ZeroSumNormal("zero_sum", core_dims=("a",), dims=("a", "b"))
        pmd.Deterministic("one_sum", zero_sum + 1 / 3, dims=(..., "a"))

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )
    post = nutpie.sample(compiled, chains=1).posterior
    assert post["zero_sum"].dims == ("chain", "draw", "a", "b")
    assert post["one_sum"].dims == ("chain", "draw", "b", "a")
    np.testing.assert_allclose(post["zero_sum"].sum(dim="a"), 0, atol=1e-5)
    np.testing.assert_allclose(post["one_sum"].sum(dim="a"), 1, atol=1e-5)


@pytest.mark.pymc
@parameterize_backends
def test_unnamed_shared(backend, gradient_backend):
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = x + rng.normal(scale=1e-2, size=100)

    x_shared = pytensor.shared(x)

    with pm.Model() as model:
        b = pm.Normal("b", 0.0, 10.0)
        pm.Normal("obs", b * x_shared, np.sqrt(1e-2), observed=y, shape=x_shared.shape)

    compiled = nutpie.compile_pymc_model(model)
    nutpie.sample(compiled)


@pytest.mark.pymc
@parameterize_backends
def test_init_point_fn(backend, gradient_backend):
    with pm.Model() as model:
        pm.HalfNormal("sigma")
        pm.Normal("mu", shape=(2, 3))

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )

    calls = []

    def init_point(model, rng, chain_id):
        assert isinstance(rng, np.random.Generator)
        calls.append(chain_id)
        return rng.normal(size=model.n_dim)

    trace = nutpie.sample(
        compiled.with_init_point_fn(init_point), chains=3, tune=50, draws=50
    )
    assert sorted(calls) == [0, 1, 2]
    trace.posterior.mu  # noqa: B018


@pytest.mark.pymc
@parameterize_backends
def test_init_point_fn_dict(backend, gradient_backend):
    with pm.Model() as model:
        pm.HalfNormal("sigma")
        pm.Normal("mu", shape=(2, 3))

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )

    calls = []

    def init_point(model, rng, chain_id):
        calls.append(chain_id)
        return {"sigma_log__": 0.5, "mu": rng.normal(size=(2, 3))}

    nutpie.sample(compiled.with_init_point_fn(init_point), chains=2, tune=50, draws=50)
    assert sorted(calls) == [0, 1]


@pytest.mark.pymc
@parameterize_backends
def test_init_point_fn_partial_dict(backend, gradient_backend):
    with pm.Model() as model:
        pm.HalfNormal("sigma")
        pm.Normal("mu", shape=(2, 3))

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )

    compiled = compiled.with_init_point_fn(
        lambda model, rng, chain_id: {"sigma_log__": 0.5}
    )
    init = compiled._make_init_point_func()

    # The position of sigma_log__ in the flat point depends on the backend.
    point = init(1, 0)
    assert np.sum(point == 0.5) == 1
    # mu is filled from the default initialization, which is jittered
    assert np.all(point[point != 0.5] != 0)
    other = init(2, 0)
    assert np.sum(other == 0.5) == 1
    assert not np.array_equal(point, other)

    nutpie.sample(compiled, chains=2, tune=50, draws=50)


@pytest.mark.pymc
@parameterize_backends
def test_init_point_fn_unknown_key(backend, gradient_backend):
    with pm.Model() as model:
        pm.HalfNormal("sigma")

    compiled = nutpie.compile_pymc_model(
        model, backend=backend, gradient_backend=gradient_backend
    )

    compiled = compiled.with_init_point_fn(lambda model, rng, chain_id: {"sigma": 0.5})
    init = compiled._make_init_point_func()

    with pytest.raises(KeyError, match="sigma_log__"):
        init(1, 0)


def _hierarchical_model(n_groups=20):
    with pm.Model() as model:
        mu = pm.Normal("mu")
        tau = pm.HalfNormal("tau")
        theta = pm.Normal("theta", mu, tau, shape=n_groups)
        pm.Normal("y", theta, 1, observed=np.zeros(n_groups))
    return model


def _hierarchical_expected(compiled, n_groups=20):
    # Everything interacts with mu and tau, theta only with themselves
    variables = compiled._unconstrained_variables()
    hyper = [i for i, var in enumerate(variables) if var in ("mu", "tau_log__")]
    expected = np.eye(n_groups + 2, dtype=bool)
    expected[hyper, :] = True
    expected[:, hyper] = True
    return expected


@pytest.mark.pymc
@pytest.mark.flow
def test_hessian_sparsity_jax():
    compiled = nutpie.compile_pymc_model(
        _hierarchical_model(), backend="jax", gradient_backend="jax"
    )
    assert compiled.hessian_sparsity is None
    compiled = compiled.with_hessian_sparsity(seed=1)
    np.testing.assert_array_equal(
        compiled.hessian_sparsity.toarray(), _hierarchical_expected(compiled)
    )

    factorization = compiled.with_factorization().factorization
    assert factorization.num_fill == 0
    assert factorization.max_parents == 2
    first = {factorization.variables[i] for i in factorization.order[:2]}
    assert first == {"mu", "tau_log__"}

    factorization = compiled.with_factorization(front=["theta"]).factorization
    # Names as in the `unconstrained_parameter` coordinate of the trace
    assert factorization.summary().index[0] == "theta_0"
    assert (
        factorization.unconstrained_parameters == compiled._unconstrained_parameters()
    )

    assert "hessian sparsity: 41 of 231 pairs nonzero" in repr(compiled)
    assert compiled.with_data().hessian_sparsity is None


@pytest.mark.pymc
def test_hessian_sparsity_numba():
    compiled = nutpie.compile_pymc_model(_hierarchical_model(), backend="numba")
    with pytest.raises(NotImplementedError, match="numba"):
        compiled.with_hessian_sparsity()

    expected = _hierarchical_expected(compiled)
    compiled = compiled.with_hessian_sparsity(expected).with_factorization()
    assert compiled.factorization.num_fill == 0
    assert "theta_3" in compiled.factorization.unconstrained_parameters
    assert repr(compiled).startswith("CompiledPyMCModel (numba, n_dim=22)")


@pytest.mark.pymc
@pytest.mark.parametrize("backend", ["numba", "jax"])
@pytest.mark.parametrize("storage", ["arrow", "zarr"])
def test_unconstrained_parameter_coords(backend, storage, tmp_path):
    with pm.Model(coords={"group": ["x", "y"]}) as model:
        pm.Normal("a")
        pm.HalfNormal("s")
        pm.Normal("b", dims="group")
    kwargs = {"gradient_backend": "jax"} if backend == "jax" else {}
    compiled = nutpie.compile_pymc_model(model, backend=backend, **kwargs)
    # Only in the trace, not a coord of the model
    assert "unconstrained_parameter" not in compiled.coords
    names = compiled._unconstrained_parameters()
    # The order of the variables depends on the backend
    assert sorted(names) == ["a", "b_0", "b_1", "s_log__"]

    sample_kwargs = {}
    if storage == "zarr":
        path = tmp_path / "trace.zarr"
        path.mkdir()
        sample_kwargs["zarr_store"] = nutpie.zarr_store.LocalStore(str(path))
    trace = nutpie.sample(
        compiled,
        chains=1,
        tune=50,
        draws=10,
        store_unconstrained=True,
        progress_bar=False,
        seed=1,
        **sample_kwargs,
    )
    coord = trace.sample_stats.coords["unconstrained_parameter"]
    assert [str(name) for name in coord.values] == names
    assert list(trace.posterior.coords["group"].values) == ["x", "y"]


@pytest.mark.pymc
def test_reserved_unconstrained_parameter():
    with pm.Model(coords={"unconstrained_parameter": [0, 1]}) as model:
        pm.Normal("a", dims="unconstrained_parameter")
    with pytest.raises(ValueError, match="unconstrained_parameter"):
        nutpie.compile_pymc_model(model)


@pytest.mark.pymc
@needs_llvm
def test_llvm_backend():
    with pm.Model(coords={"obs": range(5)}) as model:
        x = pm.Data("x", np.linspace(-1, 1, 5), dims="obs")
        mu = pm.Normal("mu")
        sigma = pm.HalfNormal("sigma")
        b = pm.Normal("b", shape=(2, 3))
        pm.Normal("y", mu + x, sigma, observed=np.zeros(5), dims="obs")
        pm.Deterministic("b2", 2 * b)
        pm.Deterministic("k", pt.argmax(b.ravel()))
        pm.Deterministic("pos", mu > 0)

    compiled = nutpie.compile_pymc_model(model, backend="llvm")
    assert repr(compiled).startswith("CompiledPyMCModel (llvm, n_dim=8)")
    # the compiled programs and their statistics
    assert compiled.logp_stats.total_s > 0
    assert compiled.expand_stats.total_s > 0
    assert compiled.logp_program.n_steps > 0
    assert "define" in compiled.logp_stats.ir()

    kwargs = {"chains": 2, "tune": 100, "draws": 50, "seed": 42, "progress_bar": False}
    trace = nutpie.sample(compiled, **kwargs)
    post = trace.posterior
    assert post.b.shape == (2, 50, 2, 3)
    np.testing.assert_allclose(post.b2, 2 * post.b)
    # integer and boolean values keep their type
    assert post.k.dtype == np.int64
    np.testing.assert_array_equal(post.k, post.b.values.reshape(2, 50, 6).argmax(-1))
    assert post.pos.dtype == bool
    np.testing.assert_array_equal(post.pos, post.mu > 0)

    # the same density as numba
    numba_compiled = nutpie.compile_pymc_model(model, backend="numba")
    point = np.linspace(-0.5, 0.5, compiled.n_dim)
    for got, expected in zip(
        compiled.logp_func(point), numba_compiled.logp_func(point), strict=True
    ):
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    # reproducible
    again = nutpie.sample(compiled, **kwargs)
    np.testing.assert_array_equal(post.mu, again.posterior.mu)

    # new data without recompiling
    shifted = nutpie.sample(compiled.with_data(x=np.full(5, 10.0)), **kwargs)
    assert post.mu.mean() > -1 and shifted.posterior.mu.mean() < -2


@pytest.mark.pymc
@needs_llvm
def test_llvm_failed_logp_is_divergence():
    with pm.Model() as model:
        a = pm.Normal("a")
        # fails for a > 3: a recoverable error of the computation
        pm.Potential("p", CheckAndRaise(ValueError, "a too large")(0.0, a < 3))

    compiled = nutpie.compile_pymc_model(model, backend="llvm")
    trace = nutpie.sample(
        compiled, chains=1, tune=100, draws=200, seed=1, progress_bar=False
    )
    assert (trace.posterior.a < 3).all()
