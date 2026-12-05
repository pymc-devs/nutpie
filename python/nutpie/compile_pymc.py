import dataclasses
import itertools
import threading
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import wraps
from importlib.util import find_spec
from math import prod
from typing import TYPE_CHECKING, Any, Literal, Union, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from nutpie import _lib
from nutpie.compiled_pyfunc import SeedType, from_pyfunc
from nutpie.sample import (
    CompiledModel,
    _check_reserved_names,
    _flatten_point,
    _wrap_init_point_fn,
)
from nutpie.sparsity import variables_from_layout

try:
    from numba.extending import intrinsic
except ImportError:

    def intrinsic(f):
        return f


if TYPE_CHECKING:
    import numba.core.ccallback
    import pymc as pm
    from pytensor.compile.mode import Mode
    from pytensor.tensor import TensorVariable, Variable


_UNCONSTRAINED_PARAMETER = "unconstrained_parameter"

# Bump when native callback or shared-data extraction semantics change.
_NUMBA_CFUNC_CACHE_VERSION = 1


def _rv_dict_to_flat_array_wrapper(
    fn: Callable[[SeedType | None], dict[str, np.ndarray]],
    names: list[str],
    shapes: list[tuple[int]],
) -> Callable[[SeedType, int], np.ndarray]:
    """
    Wraps a function that returns a dictionary of string:array key:value pairs
    and returns a single flat float64 array. Also checks that the shapes of
    the arrays match the expected shapes.

    Parameters
    ----------
    fn: Callable
        Function that takes a seed and return a dictionary of variable names
        to initial values. This function should be the output of
        pymc.initial_point.make_initial_point_fn
    names: list of str
        List of random variable names in the model
    shapes: list of tuple of int
        Shape of random variables in the model

    Returns
    -------
    seeded_array_fn: Callable
        Function that takes a seed and a chain id (ignored) and returns a
        flat, contiguous float64 array of initial values. The ordering of the random variables inside
        the array is controlled by the ``names`` parameter.
    """

    @wraps(fn)
    def seeded_array_fn(seed: SeedType | None = None, chain_id: int | None = None):
        return _flatten_point(fn(seed), names, shapes)

    return seeded_array_fn


@intrinsic
def address_as_void_pointer(typingctx, src):
    """returns a void pointer from a given memory address"""
    from numba.core import cgutils, types

    sig = types.voidptr(src)

    def codegen(cgctx, builder, sig, args):
        return builder.inttoptr(args[0], cgutils.voidptr_t)

    return sig, codegen


@dataclass(frozen=True, repr=False)
class CompiledPyMCModel(CompiledModel):
    compiled_logp_func: "numba.core.ccallback.CFunc"
    compiled_expand_func: "numba.core.ccallback.CFunc"
    # Called as `fn(seed, chain_id)`
    initial_point_func: Callable[[SeedType, int], np.ndarray]

    # The value of the shared variables with a specific key
    shared_data: dict[str, NDArray]

    # Map the shared variables to keys
    shared_var_keys: dict[Any, str]

    # The record ndarray with all the shared data pointers and shapes
    user_data: NDArray

    n_expanded: int
    shape_info: Any
    logp_func: Any
    expand_func: Any
    _n_dim: int
    _shapes: dict[str, tuple[int, ...]]
    _coords: dict[str, Any] | None
    _transform_adapt_args: dict | None = None
    # User init function `fn(model, rng, chain_id)`, see `with_init_point_fn`
    _init_point_fn: Callable | None = None

    @property
    def n_dim(self):
        return self._n_dim

    @property
    def shapes(self):
        return self._shapes

    @property
    def coords(self):
        return self._coords

    def with_data(self, **updates):
        shared_data = self.shared_data.copy()
        user_data = self.user_data.copy()
        for name, new_val in updates.items():
            key = None
            for var, var_key in self.shared_var_keys.items():
                if var.name == name:
                    if key is not None:
                        raise ValueError(f"Name of shared variable {var} is not unique")
                    key = var_key
            if key is None:
                raise KeyError(f"Unknown shared variable: {name}")
            old_val = shared_data[key]
            new_val = np.array(new_val, dtype=old_val.dtype, order="C", copy=True)
            new_val.flags.writeable = False
            if old_val.ndim != new_val.ndim:
                raise ValueError(
                    f"Shared variable {name} must have rank {old_val.ndim}"
                )
            shared_data[key] = new_val
        user_data = update_user_data(user_data, shared_data)

        return dataclasses.replace(
            self,
            shared_data=shared_data,
            user_data=user_data,
            _hessian_sparsity=None,
            _factorization=None,
        )

    def with_init_point_fn(self, init_point_fn):
        """Use a custom function to generate the initial point of each chain.

        Parameters
        ----------
        init_point_fn : Callable[[CompiledPyMCModel, np.random.Generator, int], np.ndarray | dict]
            Called as ``init_point_fn(model, rng, chain_id)``. Must return
            either a flat point on the unconstrained space with shape
            ``(n_dim,)``, or a dict mapping the names of the (transformed)
            value variables, e.g. ``"sigma_log__"``, to their values.
            Variables missing from the dict are initialized with the default
            initialization of the model.
        """
        return dataclasses.replace(self, _init_point_fn=init_point_fn)

    def _make_init_point_func(self):
        if self._init_point_fn is None:
            return self.initial_point_func

        names, shapes = _unconstrained_layout(self.shape_info, self.n_dim)

        def convert_dict(values, seed, chain_id):
            base = self.initial_point_func(seed, chain_id)
            return _flatten_point(values, names, shapes, base)

        return _wrap_init_point_fn(self._init_point_fn, self, convert_dict)

    def _make_sampler(
        self,
        settings,
        cores,
        progress_type,
        extra_callback,
        extra_callback_rate,
        store,
        stop_event=None,
    ):
        model = self._make_model(self._adapter_kwargs(settings, stop_event))
        return _lib.PySampler.from_pymc(
            settings,
            cores,
            model,
            progress_type,
            extra_callback,
            extra_callback_rate,
            store,
        )

    def _make_model(self, adapter_kwargs=None):
        expand_fn = _lib.ExpandFunc(
            self.n_dim,
            self.n_expanded,
            self.compiled_expand_func.address,
            self.user_data.ctypes.data,
            self,
        )
        logp_fn = _lib.LogpFunc(
            self.compiled_logp_func.address,
            self.user_data.ctypes.data,
            self,
        )

        var_names = self.shape_info[0]

        coords = self._coords.copy() if self._coords is not None else {}
        dim_sizes = {name: len(vals) for name, vals in coords.items()}
        dims = self.dims.copy() if self.dims is not None else {}
        var_types = ["float64"] * len(var_names)
        var_shapes = self.shape_info[2]

        variables = _lib.PyVariable.new_variables(
            var_names, var_types, var_shapes, dim_sizes, dims
        )

        outer_kwargs = {
            **(self._transform_adapt_args or {}),
            **(adapter_kwargs or {}),
        }

        def make_adapter(*args, **kwargs):
            from nutpie.flow_adapter import make_transform_adapter

            return make_transform_adapter(**outer_kwargs)(*args, **kwargs)

        return _lib.PyMcModel(
            logp_fn,
            expand_fn,
            variables,
            self.n_dim,
            dim_sizes,
            coords,
            self._make_init_point_func(),
            make_adapter,
            self._unconstrained_names,
        )

    def _detect_hessian_sparsity(self, **kwargs):
        raise NotImplementedError(
            "Detecting the Hessian sparsity is not available for the numba "
            "backend yet. Use `backend='jax', gradient_backend='jax'`, or pass "
            "the pattern with `with_hessian_sparsity(array)`."
        )

    def _unconstrained_variables(self):
        return variables_from_layout(
            *_unconstrained_layout(self.shape_info, self.n_dim)
        )

    def _repr_header(self):
        return f"CompiledPyMCModel (numba, n_dim={self.n_dim})"

    def _repr_items(self):
        items = []
        if self.shared_var_keys:
            names = ", ".join(var.name for var in self.shared_var_keys)
            items.append(("data", names))
        if self._coords:
            coords = ", ".join(f"{k} ({len(v)})" for k, v in self._coords.items())
            items.append(("coords", coords))
        return items + super()._repr_items()


def _unconstrained_layout(shape_info, n_dim):
    """Names and shapes of the value variables that make up the
    unconstrained point. They are the leading entries of ``shape_info``.
    Empty variables are skipped, as they can't be told apart from empty
    expanded variables at the boundary."""
    names, slices, shapes = shape_info
    layout = [
        (name, tuple(shape))
        for name, slice_, shape in zip(names, slices, shapes, strict=True)
        if slice_.start < slice_.stop <= n_dim
    ]
    return [name for name, _ in layout], [shape for _, shape in layout]


def update_user_data(user_data, user_data_storage):
    user_data = user_data[()]
    for key, val in user_data_storage.items():
        user_data["shared"]["data"][key] = val.ctypes.data
        user_data["shared"]["size"][key] = val.size
        user_data["shared"]["shape"][key] = val.shape
    return np.asarray(user_data)


def make_user_data(shared_var_keys, shared_data):
    record_dtype = np.dtype(
        [
            (
                "shared",
                [
                    ("data", [(key, np.uintp) for key in shared_var_keys.values()]),
                    ("size", [(key, np.uintp) for key in shared_var_keys.values()]),
                    (
                        "shape",
                        [
                            (key, np.uint, (var.ndim,))
                            for var, key in shared_var_keys.items()
                        ],
                    ),
                ],
            )
        ],
    )
    user_data = np.zeros((), dtype=record_dtype)
    update_user_data(user_data, shared_data)
    return user_data


def _compile_pymc_model_numba(
    model: "pm.Model",
    pymc_initial_point_fn: Callable[[SeedType], dict[str, np.ndarray]],
    var_names: Iterable[str] | None = None,
    **kwargs,
) -> CompiledPyMCModel:
    if find_spec("numba") is None:
        raise ImportError(
            "Numba is not installed in the current environment. "
            "Please install it with something like "
            "'mamba install -c conda-forge numba' "
            "and restart your kernel in case you are in an interactive session."
        )
    import numba

    (
        n_dim,
        n_expanded,
        logp_fn_pt,
        expand_fn_pt,
        initial_point_fn,
        shape_info,
        reparameterized_names,
    ) = _make_functions(
        model,
        mode="NUMBA",
        compute_grad=True,
        join_expanded=True,
        pymc_initial_point_fn=pymc_initial_point_fn,
        var_names=var_names,
    )

    expand_fn = expand_fn_pt.vm.jit_fn
    logp_fn = logp_fn_pt.vm.jit_fn

    shared_data = {}
    shared_var_keys = {}
    seen = set()
    for val in [*logp_fn_pt.get_shared(), *expand_fn_pt.get_shared()]:
        if val in seen:
            continue
        key = str(len(shared_data))
        shared_data[key] = np.array(val.get_value(), order="C", copy=True)
        shared_var_keys[val] = key
        seen.add(val)

    for val in shared_data.values():
        val.flags.writeable = False

    user_data = make_user_data(shared_var_keys, shared_data)

    logp_shared_keys = [shared_var_keys[var] for var in logp_fn_pt.get_shared()]
    logp_numba_raw, c_sig = _make_c_logp_func(
        n_dim, logp_fn, user_data, logp_shared_keys, shared_data
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Cannot cache compiled function .* as it uses dynamic globals",
            category=numba.NumbaWarning,  # type: ignore
        )

        logp_numba = _compile_numba_cfunc(
            logp_numba_raw,
            c_sig,
            logp_fn,
            (n_dim, user_data.dtype, tuple(logp_shared_keys)),
            **kwargs,
        )

    expand_shared_keys = [shared_var_keys[var] for var in expand_fn_pt.get_shared()]
    expand_numba_raw, c_sig_expand = _make_c_expand_func(
        n_dim, n_expanded, expand_fn, user_data, expand_shared_keys, shared_data
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Cannot cache compiled function .* as it uses dynamic globals",
            category=numba.NumbaWarning,  # type: ignore
        )

        expand_numba = _compile_numba_cfunc(
            expand_numba_raw,
            c_sig_expand,
            expand_fn,
            (n_dim, n_expanded, user_data.dtype, tuple(expand_shared_keys)),
            **kwargs,
        )

    dims, coords, unconstrained_names = _prepare_dims_and_coords(
        model, shape_info, reparameterized_names
    )

    return CompiledPyMCModel(
        _n_dim=n_dim,
        dims=dims,
        _coords=coords,
        _shapes={name: tuple(shape) for name, _, shape in zip(*shape_info)},
        compiled_logp_func=logp_numba,
        compiled_expand_func=expand_numba,
        initial_point_func=initial_point_fn,
        shared_data=shared_data,
        shared_var_keys=shared_var_keys,
        user_data=user_data,
        n_expanded=n_expanded,
        shape_info=shape_info,
        logp_func=logp_fn_pt,
        expand_func=expand_fn_pt,
        reparameterized_names=reparameterized_names,
        _unconstrained_names=unconstrained_names,
    )


@dataclass(frozen=True, repr=False)
class CompiledPyMCLLVMModel(CompiledModel):
    """A PyMC model compiled by PyTensor's LLVM backend.

    The sampler calls the compiled functions through pytensor_llvm's C API, without
    Python. ``logp_program`` / ``expand_program`` are the compiled programs (steps,
    profiles: ``program.set_profiling(True)`` before sampling, then
    ``program.profile_report()``), ``logp_stats`` / ``expand_stats`` the statistics
    of their compilation (``stats.ir()`` for the generated LLVM IR).
    """

    # Called as `fn(seed, chain_id)`
    initial_point_func: Callable[[SeedType, int], np.ndarray]

    # The value of the shared variables with a specific key
    shared_data: dict[str, NDArray]
    # Map the shared variables to keys
    shared_var_keys: dict[Any, str]

    shape_info: Any
    # The compiled pytensor functions
    logp_func: Any
    expand_func: Any
    # Item type of each expanded variable in the trace
    _expand_types: list[str]
    # May a call run parallel loops on pytensor_llvm's thread pool?
    _parallel: bool
    _n_dim: int
    _shapes: dict[str, tuple[int, ...]]
    _coords: dict[str, Any] | None
    _transform_adapt_args: dict | None = None
    # User init function `fn(model, rng, chain_id)`, see `with_init_point_fn`
    _init_point_fn: Callable | None = None

    @property
    def n_dim(self):
        return self._n_dim

    @property
    def shapes(self):
        return self._shapes

    @property
    def coords(self):
        return self._coords

    @property
    def logp_program(self):
        """The compiled program of the logp function (`pytensor.link.llvm.Program`)."""
        return self.logp_func.maker.linker.program

    @property
    def expand_program(self):
        """The compiled program of the expand function."""
        return self.expand_func.maker.linker.program

    @property
    def logp_stats(self):
        """Compile statistics of the logp function (`pytensor.link.llvm.Stats`)."""
        return self.logp_func.maker.linker.stats

    @property
    def expand_stats(self):
        """Compile statistics of the expand function."""
        return self.expand_func.maker.linker.stats

    def with_data(self, **updates):
        shared_data = self.shared_data.copy()
        for name, new_val in updates.items():
            keys = [
                key for var, key in self.shared_var_keys.items() if var.name == name
            ]
            if not keys:
                raise KeyError(f"Unknown shared variable: {name}")
            if len(keys) > 1:
                raise ValueError(f"Name of shared variable {name} is not unique")
            (key,) = keys
            old_val = shared_data[key]
            new_val = np.array(new_val, dtype=old_val.dtype, order="C", copy=True)
            new_val.flags.writeable = False
            if old_val.ndim != new_val.ndim:
                raise ValueError(
                    f"Shared variable {name} must have rank {old_val.ndim}"
                )
            shared_data[key] = new_val
        return dataclasses.replace(
            self,
            shared_data=shared_data,
            _hessian_sparsity=None,
            _factorization=None,
        )

    def with_init_point_fn(self, init_point_fn):
        """Use a custom function to generate the initial point of each chain.

        See `CompiledPyMCModel.with_init_point_fn`.
        """
        return dataclasses.replace(self, _init_point_fn=init_point_fn)

    def _make_init_point_func(self):
        if self._init_point_fn is None:
            return self.initial_point_func

        names, shapes = _unconstrained_layout(self.shape_info, self.n_dim)

        def convert_dict(values, seed, chain_id):
            base = self.initial_point_func(seed, chain_id)
            return _flatten_point(values, names, shapes, base)

        return _wrap_init_point_fn(self._init_point_fn, self, convert_dict)

    def _make_sampler(
        self,
        settings,
        cores,
        progress_type,
        extra_callback,
        extra_callback_rate,
        store,
        stop_event=None,
    ):
        model = self._make_model(self._adapter_kwargs(settings, stop_event))
        return _lib.PySampler.from_pymc_llvm(
            settings,
            cores,
            model,
            progress_type,
            extra_callback,
            extra_callback_rate,
            store,
        )

    def _c_function(self, fn):
        """A new reference to the C function of `fn`, its API table, and per input
        None for the point or the key of the shared variable it is."""
        program = fn.maker.linker.program
        inputs = [
            self.shared_var_keys[fn.maker.inputs[pos].variable]
            if fn.maker.inputs[pos].implicit
            else None
            for pos in program.input_positions
        ]
        return (program.c_function(), program.c_api_table()), inputs

    def _make_model(self, adapter_kwargs=None):
        var_names = self.shape_info[0]
        coords = self._coords.copy() if self._coords is not None else {}
        dim_sizes = {name: len(vals) for name, vals in coords.items()}
        dims = self.dims.copy() if self.dims is not None else {}
        variables = _lib.PyVariable.new_variables(
            var_names, self._expand_types, self.shape_info[2], dim_sizes, dims
        )

        outer_kwargs = {
            **(self._transform_adapt_args or {}),
            **(adapter_kwargs or {}),
        }

        def make_adapter(*args, **kwargs):
            from nutpie.flow_adapter import make_transform_adapter

            return make_transform_adapter(**outer_kwargs)(*args, **kwargs)

        logp, logp_inputs = self._c_function(self.logp_func)
        expand, expand_inputs = self._c_function(self.expand_func)
        return _lib.PyMcLlvmModel(
            logp,
            logp_inputs,
            expand,
            expand_inputs,
            self.shared_data,
            variables,
            self.n_dim,
            dim_sizes,
            coords,
            self._make_init_point_func(),
            parallel=self._parallel,
            transform_adapter=make_adapter,
            unconstrained_names=self._unconstrained_names,
        )

    def _detect_hessian_sparsity(self, **kwargs):
        raise NotImplementedError(
            "Detecting the Hessian sparsity is not available for the llvm "
            "backend yet. Use `backend='jax', gradient_backend='jax'`, or pass "
            "the pattern with `with_hessian_sparsity(array)`."
        )

    def _unconstrained_variables(self):
        return variables_from_layout(
            *_unconstrained_layout(self.shape_info, self.n_dim)
        )

    def _repr_header(self):
        return f"CompiledPyMCModel (llvm, n_dim={self.n_dim})"

    def _repr_items(self):
        items = []
        if self.shared_var_keys:
            names = ", ".join(var.name for var in self.shared_var_keys)
            items.append(("data", names))
        if self._coords:
            coords = ", ".join(f"{k} ({len(v)})" for k, v in self._coords.items())
            items.append(("coords", coords))
        compile_s = self.logp_stats.total_s + self.expand_stats.total_s
        items.append(("compile time", f"{compile_s:.2f} s"))
        return items + super()._repr_items()


def _trace_item_type(dtype) -> str:
    """How values of a PyTensor dtype are stored in the trace (see the Rust side's
    `DType::item_type`)."""
    dtype = np.dtype(dtype)
    if dtype in (np.float64, np.float32, np.uint64):
        return dtype.name
    if dtype == np.bool_:
        return "bool"
    if dtype.kind in "iu":
        return "int64"
    raise ValueError(f"Unsupported dtype of a traced variable: {dtype}")


def _compile_pymc_model_llvm(
    model: "pm.Model",
    pymc_initial_point_fn: Callable[[SeedType], dict[str, np.ndarray]],
    var_names: Iterable[str] | None = None,
    **kwargs,
) -> CompiledPyMCLLVMModel:
    from pytensor.compile.mode import get_mode

    # Options of the LLVM linker (`pytensor.link.llvm.LLVMLinker`): the point and the
    # shared values we pass are C-contiguous. Parallel loops are off by default: the
    # chains already use the cores.
    link_kwargs = {"input_layout": "c", "parallel": False, **kwargs}
    mode = get_mode("LLVM").clone(link_kwargs=link_kwargs)

    (
        n_dim,
        _,
        logp_fn_pt,
        expand_fn_pt,
        initial_point_fn,
        shape_info,
        reparameterized_names,
    ) = _make_functions(
        model,
        mode=mode,
        compute_grad=True,
        join_expanded=False,
        pymc_initial_point_fn=pymc_initial_point_fn,
        var_names=var_names,
    )

    shared_data = {}
    shared_var_keys = {}
    for val in [*logp_fn_pt.get_shared(), *expand_fn_pt.get_shared()]:
        if val in shared_var_keys:
            continue
        key = str(len(shared_data))
        shared_data[key] = np.array(val.get_value(), order="C", copy=True)
        shared_data[key].flags.writeable = False
        shared_var_keys[val] = key

    expand_fgraph = expand_fn_pt.maker.fgraph
    expand_types = [
        _trace_item_type(expand_fgraph.outputs[pos].type.dtype)
        for pos in expand_fn_pt.maker.linker.program.output_positions
    ]

    dims, coords, unconstrained_names = _prepare_dims_and_coords(
        model, shape_info, reparameterized_names
    )

    return CompiledPyMCLLVMModel(
        _n_dim=n_dim,
        dims=dims,
        _coords=coords,
        _shapes={name: tuple(shape) for name, _, shape in zip(*shape_info)},
        initial_point_func=initial_point_fn,
        shared_data=shared_data,
        shared_var_keys=shared_var_keys,
        shape_info=shape_info,
        logp_func=logp_fn_pt,
        expand_func=expand_fn_pt,
        _expand_types=expand_types,
        _parallel=link_kwargs["parallel"],
        reparameterized_names=reparameterized_names,
        _unconstrained_names=unconstrained_names,
    )


def _prepare_dims_and_coords(model, shape_info, reparameterized_names):
    coords = {}
    for name, vals in model.coords.items():
        if vals is None:
            vals = pd.RangeIndex(int(model.dim_lengths[name].eval()))
        coords[name] = pd.Index(vals)

    unconstrained_names = []
    for base, _, shape in zip(*shape_info):
        if base not in [var.name for var in model.value_vars]:
            continue
        for idx in itertools.product(*[range(length) for length in shape]):
            if len(idx) == 0:
                unconstrained_names.append(base)
            else:
                unconstrained_names.append(f"{base}_{'.'.join(str(i) for i in idx)}")

    names, _, shape_list = shape_info

    shape_by_name = {n: tuple(s) for n, s in zip(names, shape_list)}
    value_to_rv = {v.name: rv.name for v, rv in model.values_to_rvs.items()}

    dims = dict(model.named_vars_to_dims)
    for value_name in reparameterized_names:
        rv_name = value_to_rv.get(value_name)
        if rv_name is None:
            continue
        rv_dims = dims.get(rv_name)
        if rv_dims is None:
            continue
        if shape_by_name.get(rv_name) == shape_by_name.get(value_name):
            dims[value_name] = rv_dims

    _check_reserved_names(coords, dims)
    return dims, coords, unconstrained_names


def _compile_pymc_model_jax(
    model,
    *,
    gradient_backend=None,
    pymc_initial_point_fn: Callable[[SeedType], dict[str, np.ndarray]],
    var_names: Iterable[str] | None = None,
    **kwargs,
):
    if find_spec("jax") is None:
        raise ImportError(
            "Jax is not installed in the current environment. "
            "Please install it with something like "
            "'mamba install -c conda-forge jax' "
            "and restart your kernel in case you are in an interactive session."
        )
    import jax

    if gradient_backend is None:
        gradient_backend = "pytensor"
    elif gradient_backend not in ["jax", "pytensor"]:
        raise ValueError(f"Unknown gradient backend: {gradient_backend}")

    (
        n_dim,
        _,
        logp_fn_pt,
        expand_fn_pt,
        initial_point_fn,
        shape_info,
        reparameterized_names,
    ) = _make_functions(
        model,
        mode="JAX",
        compute_grad=gradient_backend == "pytensor",
        join_expanded=False,
        pymc_initial_point_fn=pymc_initial_point_fn,
        var_names=var_names,
    )

    logp_fn = logp_fn_pt.vm.jit_fn
    expand_fn = expand_fn_pt.vm.jit_fn

    logp_shared_names = [var.name for var in logp_fn_pt.get_shared()]
    expand_shared_names = [var.name for var in expand_fn_pt.get_shared()]

    if gradient_backend == "jax":
        orig_logp_fn = logp_fn._fun

        def logp_fn_jax_grad(x, *shared):
            return jax.value_and_grad(lambda x: orig_logp_fn(x, *shared)[0])(x)

        # static_argnums = list(range(1, len(logp_shared_names) + 1))
        logp_fn_jax_grad = jax.jit(
            logp_fn_jax_grad,
            # static_argnums=static_argnums,
        )

        logp_fn = logp_fn_jax_grad
    else:
        orig_logp_fn = None

    shared_data = {}
    shared_vars = {}
    seen = set()
    for val in [*logp_fn_pt.get_shared(), *expand_fn_pt.get_shared()]:
        if val.name in shared_data and val not in seen:
            raise ValueError(f"Shared variables must have unique names: {val.name}")
        shared_data[val.name] = jax.numpy.asarray(val.get_value())
        shared_vars[val.name] = val
        seen.add(val)

    def make_logp_func():
        def logp(_x, **shared):
            logp, grad = logp_fn(_x, *[shared[name] for name in logp_shared_names])
            return float(logp), np.asarray(grad, dtype="float64", order="C")

        return logp

    names, _slices, shapes = shape_info
    # TODO do not cast to float64
    dtypes = [np.dtype("float64")] * len(names)

    def make_expand_func(seed1, seed2, chain):
        # TODO handle seeds
        def expand(_x, **shared):
            values = expand_fn(_x, *[shared[name] for name in expand_shared_names])
            return {
                name: np.asarray(val, order="C", dtype=dtype).reshape(shape)
                for name, val, dtype, shape in zip(
                    names, values, dtypes, shapes, strict=True
                )
            }

        return expand

    dims, coords, unconstrained_names = _prepare_dims_and_coords(
        model, shape_info, reparameterized_names
    )

    return from_pyfunc(
        ndim=n_dim,
        make_logp_fn=make_logp_func,
        make_expand_fn=make_expand_func,
        make_initial_point_fn=initial_point_fn,
        init_point_layout=_unconstrained_layout(shape_info, n_dim),
        expanded_dtypes=dtypes,
        expanded_shapes=shapes,
        expanded_names=names,
        shared_data=shared_data,
        dims=dims,
        coords=coords,
        raw_logp_fn=orig_logp_fn,
        reparameterized_names=reparameterized_names,
        unconstrained_names=unconstrained_names,
    )


def compile_pymc_model(
    model: "pm.Model",
    *,
    backend: Literal["numba", "llvm", "jax"] = "numba",
    gradient_backend: Literal["pytensor", "jax"] = "pytensor",
    initial_points: dict[Union["Variable", str], np.ndarray | float | int]
    | None = None,
    jitter_rvs: set["TensorVariable"] | None = None,
    default_initialization_strategy: Literal[
        "support_point", "prior"
    ] = "support_point",
    var_names: Iterable[str] | None = None,
    freeze_model: bool | None = None,
    **kwargs,
) -> CompiledModel:
    """Compile necessary functions for sampling a pymc model.

    Parameters
    ----------
    model : pymc.Model
        The model to compile.
    backend : ["jax", "numba", "llvm"]
        The pytensor backend that is used to compile the logp function. "llvm"
        (PyTensor's experimental LLVM backend) needs pytensor_llvm.
    gradient_backend: ["pytensor", "jax"]
        Which library is used to compute the gradients. This can only be changed
        to "jax" if the jax backend is used.
    jitter_rvs : set
        The set (or list or tuple) of random variables for which a U(-1, +1)
        jitter should be added to the initial value. Only available for
        variables that have a transform or real-valued support.
    default_initialization_strategy : str
        Which of { "support_point", "prior" } to prefer if the initval setting
        for an RV is None.
    initial_points : dict
        Initial value (strategies) to use instead of what's specified in
        `Model.initial_values`.
    var_names : list[str] | None
        A list of variables to store in the trace. If None, store all variables.
    freeze_model : bool | None
        Freeze all dimensions and shared variables to treat them as compile time
        constants.
    **kwargs
        With the llvm backend: options of the LLVM linker (``parallel``,
        ``opt_level``, ``fastmath``, ...; see ``pytensor.link.llvm.LLVMLinker``).
        Otherwise additional Numba callback compilation options. With recent PyTensor
        versions, callback caching follows ``pytensor.config.numba__cache``
        by default; pass ``cache=False`` to disable it. Shared data remains
        runtime input and can be updated with ``with_data``.

    Returns
    -------
    compiled_model : CompiledPyMCModel
        A compiled model object.

    """
    if find_spec("pymc") is None:
        raise ImportError(
            "PyMC is not installed in the current environment. "
            "Please install it with something like "
            "'mamba install -c conda-forge pymc numba' "
            "and restart your kernel in case you are in an interactive session."
        )

    if gradient_backend is not None:
        gradient_backend = gradient_backend.lower()  # type: ignore[assignment]
    if backend is not None:
        backend = backend.lower()  # type: ignore[assignment]

    from pymc.initial_point import make_initial_point_fn
    from pymc.model.transform.optimization import freeze_dims_and_data

    if freeze_model is None:
        freeze_model = backend == "jax"

    if freeze_model:
        # The fgraph roundtrip in freeze_dims_and_data does not carry over
        # check_bounds, so restore it explicitly.
        check_bounds = model.check_bounds
        model = freeze_dims_and_data(model)
        model.check_bounds = check_bounds

    if default_initialization_strategy == "support_point" and jitter_rvs is None:
        jitter_rvs = set(model.free_RVs)

    initial_point_fn = make_initial_point_fn(
        model=model,
        overrides=initial_points,
        default_strategy=default_initialization_strategy,
        jitter_rvs=jitter_rvs,
        return_transformed=True,
    )

    initial_point_fn = _wrap_with_lock(initial_point_fn)

    if backend.lower() == "numba":
        if gradient_backend == "jax":
            raise ValueError("Gradient backend cannot be jax when using numba backend")
        return _compile_pymc_model_numba(
            model=model,
            pymc_initial_point_fn=initial_point_fn,
            var_names=var_names,
            **kwargs,
        )
    elif backend.lower() == "llvm":
        if gradient_backend == "jax":
            raise ValueError("Gradient backend cannot be jax when using llvm backend")
        return _compile_pymc_model_llvm(
            model=model,
            pymc_initial_point_fn=initial_point_fn,
            var_names=var_names,
            **kwargs,
        )
    elif backend.lower() == "jax":
        return _compile_pymc_model_jax(
            model=model,
            gradient_backend=gradient_backend,
            pymc_initial_point_fn=initial_point_fn,
            var_names=var_names,
            **kwargs,
        )
    else:
        raise ValueError(f"Backend must be one of numba, llvm and jax. Got {backend}")


def _wrap_with_lock(func: Callable) -> Callable:
    lock = threading.Lock()

    @wraps(func)
    def wrapper(*args, **kwargs):
        with lock:
            return func(*args, **kwargs)

    return wrapper


def _compute_shapes(model) -> dict[str, tuple[int, ...]]:
    import pytensor
    from pymc.initial_point import make_initial_point_fn
    from pytensor.tensor import as_tensor

    point = make_initial_point_fn(model=model, return_transformed=True)(0)

    trace_vars = {
        var.name: var
        for var in model.value_vars + model.free_RVs + model.deterministics
        if var not in model.observed_RVs + model.potentials
    }

    shape_func = pytensor.function(
        inputs=[],
        outputs=[as_tensor(var.shape) for var in trace_vars.values()],
        givens=(
            [(obs, model.rvs_to_values[obs]) for obs in model.observed_RVs]
            + [(trace_vars[name], point[name]) for name in trace_vars if name in point]
        ),
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )
    return dict(zip(trace_vars.keys(), shape_func()))


def _make_functions(
    model: "pm.Model",
    *,
    mode: Union[Literal["JAX", "NUMBA"], "Mode"],
    compute_grad: bool,
    join_expanded: bool,
    pymc_initial_point_fn: Callable[[SeedType], dict[str, np.ndarray]],
    var_names: Iterable[str] | None = None,
) -> tuple[
    int,
    int,
    Callable,
    Callable,
    Callable,
    tuple[list[str], list[slice], list[tuple[int, ...]]],
    list[str],
]:
    """
    Compile functions required by nuts-rs from a given PyMC model.

    Parameters
    ----------
    model: pymc.Model
        The model to compile
    mode: str or Mode
        Pytensor compile mode: "NUMBA", "JAX", or a ``Mode`` (the LLVM backend)
    compute_grad: bool
        Whether to compute gradients using pytensor. Must be True if mode is
        "NUMBA", otherwise False implies Jax will be used to compute gradients
    join_expanded: bool
        Whether to join the expanded variables into a single array. If False,
        the expanded variables will be returned as a list of arrays.
    pymc_initial_point_fn: Callable
        Initial point function created by
        pymc.initial_point.make_initial_point_fn
    var_names:
        Names of variables to store in the trace. Defaults to all variables.

    Returns
    -------
    num_free_vars: int
        Number of free (root) random variables in the model
    num_expanded: int
        Total number of all random variables (root and dependent) in the model
    logp_fn_pt: Callable
        Compiled pytensor log probability function. If compute_grad is True, the
        function will return both the logp and the gradient, otherwise only the
        logp is returned.
    expand_fn_pt: Callable
        Compiled pytensor function that computes the remaining variables for the
        trace
    initial_point_fn: Callable
        Python function that takes a random seed and returns a flat array of
        initial values
    param_data: tuple of lists
        Tuple containing data necessary to unravel a flat array of model
        variables back into a ragged list of arrays. The first list contains the
        names of the variables, the second list contains the slices that
        correspond to the variables in the flat array, and the third list
        contains the shapes of the variables.
    """
    import pytensor.tensor as pt
    from pymc.pytensorf import compile as compile_pymc
    from pytensor.graph import clone_replace, rewrite_graph

    shapes = _compute_shapes(model)

    # Make logp_dlogp_function
    joined = pt.dvector("__joined_variables")

    value_vars = [model.rvs_to_values[var] for var in model.free_RVs]

    logp = model.logp()

    rewrites = ["canonicalize", "stabilize"]
    if not model.check_bounds:
        rewrites.append("local_remove_check_parameter")

    logp = rewrite_graph(logp, include=rewrites)

    if compute_grad:
        grads = pt.grad(logp, value_vars)
        grad = pt.concatenate(
            [
                pt.as_tensor(grad, allow_xtensor_conversion=True).ravel()
                for grad in grads
            ]
        )

    count = 0
    joined_slices = []
    joined_shapes = []
    joined_names = []

    splits = []

    for var in model.free_RVs:
        value_var = model.rvs_to_values[var]
        joined_names.append(value_var.name)
        shape = shapes[value_var.name]
        joined_shapes.append(shape)
        length = prod(shape)
        slice_val = slice(count, count + length)
        joined_slices.append(slice_val)
        count += length

        splits.append(length)

    num_free_vars = count

    initial_point_fn = _rv_dict_to_flat_array_wrapper(
        pymc_initial_point_fn, names=joined_names, shapes=joined_shapes
    )

    joined = pt.TensorType("float64", shape=(num_free_vars,))(
        name="_unconstrained_point"
    )

    use_split = False
    if use_split:
        variables = pt.split(joined, splits, len(splits))
    else:
        variables = [joined[slice_val] for slice_val in joined_slices]

    replacements = {
        model.rvs_to_values[var]: value.reshape(shape).astype(var.dtype)
        for var, shape, value in zip(
            model.free_RVs,
            joined_shapes,
            variables,
        )
    }

    if compute_grad:
        (logp, grad) = clone_replace([logp, grad], replacements)
        # The sampler works in float64, whatever floatX is
        logp, grad = logp.astype("float64"), grad.astype("float64")
        with model:
            logp_fn_pt = compile_pymc((joined,), (logp, grad), mode=mode)
    else:
        (logp,) = clone_replace([logp], replacements)
        with model:
            logp_fn_pt = compile_pymc((joined,), (logp,), mode=mode)

    reparameterized_names = [
        model.rvs_to_values[var].name
        for var in model.free_RVs
        if model.rvs_to_transforms.get(var) is not None
    ]

    # Make function that computes remaining variables for the trace
    remaining_rvs = [
        var for var in model.unobserved_value_vars if var.name not in joined_names
    ]

    if var_names is not None:
        names = set(var_names)
        remaining_rvs = [var for var in remaining_rvs if var.name in names]

    all_names = joined_names.copy()
    all_slices = joined_slices.copy()
    all_shapes = joined_shapes.copy()
    count = num_free_vars
    identity_free = list(variables)

    for var in remaining_rvs:
        all_names.append(var.name)
        shape = cast(tuple[int, ...], shapes[var.name])
        all_shapes.append(shape)
        length = prod(shape)
        all_slices.append(slice(count, count + length))
        count += length

    num_expanded = count

    if join_expanded:
        allvars = [
            pt.concatenate(
                [
                    *[v.ravel() for v in identity_free],
                    *[
                        pt.as_tensor(var, allow_xtensor_conversion=True).ravel()
                        for var in remaining_rvs
                    ],
                ]
            )
        ]
    else:
        allvars = [
            *[
                value.reshape(shape)
                for value, shape in zip(identity_free, joined_shapes, strict=True)
            ],
            *[
                pt.as_tensor(var, allow_xtensor_conversion=True)
                for var in remaining_rvs
            ],
        ]
    with model:
        expand_fn_pt = compile_pymc(
            (joined,),
            allvars,
            givens=list(replacements.items()),
            mode=mode,
        )

    return (
        num_free_vars,
        num_expanded,
        logp_fn_pt,
        expand_fn_pt,
        initial_point_fn,
        (all_names, all_slices, all_shapes),
        reparameterized_names,
    )


def _compile_numba_cfunc(fn, signature, graph_fn, abi_key, **kwargs):
    import numba

    try:
        from pytensor import config
        from pytensor.link.numba.cache import (
            CACHED_SRC_FUNCTIONS,
            compile_numba_function_src,
            hash_from_pickle_dump,
        )
        from pytensor.link.numba.dispatch.basic import numba_njit
    except ImportError:
        return numba.cfunc(signature, **kwargs)(fn)

    graph_cache = config.numba__cache
    cache = kwargs.pop("cache", graph_cache)
    # TODO: Expose PyTensor helpers for cache-key lookup and callable wrapping
    # to avoid accessing its registry and duplicating its cache wrapper here.
    graph_key = CACHED_SRC_FUNCTIONS.get(graph_fn.py_func)
    if not cache or not graph_cache or graph_key is None:
        return numba.cfunc(signature, cache=cache, **kwargs)(fn)

    cache_key = hash_from_pickle_dump(
        (_NUMBA_CFUNC_CACHE_VERSION, fn.__name__, graph_key, signature, abi_key, kwargs)
    )
    # Same strategy as PyTensor's numba_funcify_ensure_cache: keep the callable
    # in globals so its fresh dispatcher UUID isn't hashed as a closure value.
    callback = numba_njit(fn, **({"fastmath": False} | kwargs))
    arguments = ", ".join(f"arg{i}" for i in range(len(signature.args)))
    generated = compile_numba_function_src(
        f"def {fn.__name__}({arguments}): return callback({arguments})",
        fn.__name__,
        global_env={"callback": callback, "__name__": __name__},
        cache_key=cache_key,
    )
    return numba.cfunc(signature, cache=True, **kwargs)(generated)


def make_extraction_fn(inner, shared_data, shared_var_keys, record_dtype):
    import numba
    from numba import literal_unroll
    from numba.cpython.unsafe.tuple import alloca_once, tuple_setitem

    if not shared_var_keys:

        @numba.njit(inline="always")
        def extract_shared(x, user_data_):
            return inner(x)

        return extract_shared

    shared_metadata = tuple(
        [
            key,
            len(shared_data[key].shape),
            (0,) * shared_data[key].ndim,
            np.dtype(shared_data[key].dtype),
        ]
        for key in shared_var_keys
    )

    indices = tuple(range(len(shared_var_keys)))
    # Only the types seed the tuple; every entry is replaced from user_data.
    # Capturing the real arrays can prevent caching when observations are large.
    shared_tuple = tuple(
        np.empty((0,) * shared_data[key].ndim, dtype=shared_data[key].dtype)
        for key in shared_var_keys
    )

    @intrinsic
    def tuple_setitem_literal(typingctx, tup, idx, val):
        """Return a copy of the tuple with item at *idx* replaced with *val*."""
        if not isinstance(idx, numba.types.IntegerLiteral):
            return

        idx_val = idx.literal_value
        assert idx_val >= 0
        assert idx_val < len(tup)

        import llvmlite

        def codegen(context, builder, signature, args):
            tup, idx, val = args
            stack = alloca_once(builder, tup.type)
            builder.store(tup, stack)
            # Unsafe load on unchecked bounds.  Poison value maybe returned.
            tuple_idx = llvmlite.ir.IntType(32)(idx_val)
            offptr = builder.gep(stack, [idx.type(0), tuple_idx], inbounds=True)
            builder.store(val, offptr)
            return builder.load(stack)

        sig = tup(tup, idx, tup[idx_val])
        return sig, codegen

    def extract_array(user_data, index):
        pass

    @numba.extending.overload(extract_array, inline="always")
    def impl_extract_array(user_data, index):
        if not isinstance(index, numba.types.Literal):
            return

        index = index.literal_value

        name, ndim, base_shape, dtype = shared_metadata[index]

        def impl(user_data, index):
            data_ptr = address_as_void_pointer(user_data["data"][name][()])
            data = numba.carray(data_ptr, int(user_data["size"][name][()]), dtype)

            shape = user_data["shape"][name]

            assert len(shape) == len(base_shape)

            shape_ = base_shape

            # For some reason I get typing errors without this if condition
            if ndim > 0:
                for i in range(ndim):
                    shape_ = tuple_setitem(shape_, i, shape[i])

            return data.reshape(shape_)

        return impl

    @numba.njit(inline="always")
    def extract_shared(x, user_data_):
        user_data = numba.carray(user_data_, (), record_dtype)

        _shared_tuple = shared_tuple
        for index in literal_unroll(indices):
            dat = extract_array(user_data["shared"], index)
            _shared_tuple = tuple_setitem_literal(_shared_tuple, index, dat)

        return inner(x, *_shared_tuple)

    return extract_shared


def _make_c_logp_func(n_dim, logp_fn, user_data, shared_keys, shared_data):
    import numba

    extract = make_extraction_fn(logp_fn, shared_data, shared_keys, user_data.dtype)

    c_sig = numba.types.int64(
        numba.types.uint64,
        numba.types.CPointer(numba.types.double),
        numba.types.CPointer(numba.types.double),
        numba.types.CPointer(numba.types.double),
        numba.types.voidptr,
    )

    def logp_numba(dim, x_, out_, logp_, user_data_):
        if dim != n_dim:
            return -1

        try:
            x = numba.carray(x_, (n_dim,))
            out = numba.carray(out_, (n_dim,))
            logp = numba.carray(logp_, ())

            logp_val, grad = extract(x, user_data_)
            logp[()] = logp_val
            out[...] = grad

            if not np.all(np.isfinite(out)):
                return 3
            if not np.isfinite(logp_val):
                return 4
            # if np.any(out == 0):
            #    return 4
        except Exception:  # noqa: BLE001
            return 1
        return 0

    return logp_numba, c_sig


def _make_c_expand_func(
    n_dim, n_expanded, expand_fn, user_data, shared_var_keys, shared_data
):
    import numba

    extract = make_extraction_fn(
        expand_fn, shared_data, shared_var_keys, user_data.dtype
    )

    c_sig = numba.types.int64(
        numba.types.uint64,
        numba.types.uint64,
        numba.types.CPointer(numba.types.double),
        numba.types.CPointer(numba.types.double),
        numba.types.voidptr,
    )

    def expand_numba(dim, expanded, x_, out_, user_data_):
        if dim != n_dim:
            return -1
        if expanded != n_expanded:
            return -1

        try:
            x = numba.carray(x_, (n_dim,))
            out = numba.carray(out_, (n_expanded,))

            (values,) = extract(x, user_data_)
            out[...] = values

        except Exception:  # noqa: BLE001
            return -2
        return 0

    return expand_numba, c_sig
