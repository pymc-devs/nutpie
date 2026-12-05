//! PyMC models compiled by PyTensor's LLVM backend, called through its C API
//! (`pytensor_llvm.h` in pytensor's `rust/pytensor-llvm/include`).
//!
//! From Python we get, per function (logp and expand), a `PtFunction*` reference and
//! the `PtFunctionApi` table that goes with it; nothing links against the extension.
//! The model holds the functions; every chain's density (`Model::math`) opens its own
//! session of each, which is all the state a call needs. Calls take no GIL.

use std::{
    collections::HashMap,
    ffi::{c_char, c_void, CStr},
    ptr::NonNull,
    sync::Arc,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use nuts_rs::{CpuLogpFunc, CpuMath, HasDims, InitPositionError, LogpError, Model, Value};
use pyo3::{
    pyclass, pymethods,
    types::{PyAnyMethods, PyDict, PyDictMethods, PyNone},
    Bound, BoundObject, Py, PyAny, Python,
};
use rand::Rng;
use thiserror::Error;

use crate::{
    common::{call_init_point_func, ExpandedVector, HasVariables, PyValue, PyVariable},
    wrapper::{no_adapter, FlowAdapter, PyTransformAdapt},
};

// ------------------------------------------------------------------ the C API

const PT_ABI_VERSION: u32 = 1;
/// Error codes of `call` need API version 4.
const PT_MIN_API_VERSION: u32 = 4;

const PT_ERR_RUNTIME: i32 = 1;
const PT_ERR_ARGUMENT: i32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct PtArray {
    data: *mut u8,
    shape: *mut i64,
    strides: *mut i64,
    owner: *mut c_void,
    ndim: i32,
    dtype: i32,
    flags: i32,
}

const _: () = assert!(size_of::<PtArray>() == 48);

#[repr(C)]
struct PtTypeInfo {
    dtype: i32,
    ndim: i32,
    static_shape: *const i64,
}

type PtFunction = c_void;
type PtSession = c_void;

#[repr(C)]
struct PtFunctionApi {
    abi_version: u32,
    api_version: u32,
    function_incref: unsafe extern "C" fn(*const PtFunction),
    function_decref: unsafe extern "C" fn(*const PtFunction),
    n_inputs: unsafe extern "C" fn(*const PtFunction) -> usize,
    n_outputs: unsafe extern "C" fn(*const PtFunction) -> usize,
    input_type: unsafe extern "C" fn(*const PtFunction, usize, *mut PtTypeInfo) -> i32,
    output_type: unsafe extern "C" fn(*const PtFunction, usize, *mut PtTypeInfo) -> i32,
    session_new: unsafe extern "C" fn(*const PtFunction) -> *mut PtSession,
    session_free: unsafe extern "C" fn(*mut PtSession),
    call: unsafe extern "C" fn(*mut PtSession, *const PtArray, *mut PtArray) -> i32,
    last_error: unsafe extern "C" fn(*const PtSession) -> *const c_char,
    buffer_decref: unsafe extern "C" fn(*mut c_void),
    seed: unsafe extern "C" fn(*mut PtSession, u64),
    set_parallel: unsafe extern "C" fn(*mut PtSession, i32),
}

/// The dtypes of the C API (`PT_FLOAT64` etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DType {
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    U16,
    U32,
    U64,
}

impl DType {
    fn from_code(code: i32) -> Result<Self> {
        use DType::*;
        Ok(match code {
            0 => F64,
            1 => F32,
            2 => I64,
            3 => I32,
            4 => I16,
            5 => I8,
            6 => U8,
            7 => Bool,
            8 => U16,
            9 => U32,
            10 => U64,
            _ => bail!("unknown dtype code {code}"),
        })
    }

    fn code(self) -> i32 {
        self as i32
    }

    fn itemsize(self) -> usize {
        use DType::*;
        match self {
            F64 | I64 | U64 => 8,
            F32 | I32 | U32 => 4,
            I16 | U16 => 2,
            I8 | U8 | Bool => 1,
        }
    }

    /// numpy's kind character and item size.
    fn numpy(self) -> (char, usize) {
        use DType::*;
        let kind = match self {
            F64 | F32 => 'f',
            I64 | I32 | I16 | I8 => 'i',
            U64 | U32 | U16 | U8 => 'u',
            Bool => 'b',
        };
        (kind, self.itemsize())
    }

    /// How values of this dtype are stored in the trace.
    fn item_type(self) -> nuts_rs::ItemType {
        use DType::*;
        match self {
            F64 => nuts_rs::ItemType::F64,
            F32 => nuts_rs::ItemType::F32,
            U64 => nuts_rs::ItemType::U64,
            Bool => nuts_rs::ItemType::Bool,
            I64 | I32 | I16 | I8 | U32 | U16 | U8 => nuts_rs::ItemType::I64,
        }
    }
}

/// The type of an argument: dtype and static lengths (None where only known at run time).
#[derive(Clone, Debug)]
struct ArgType {
    dtype: DType,
    shape: Vec<Option<u64>>,
}

impl ArgType {
    /// Whether an array of `shape` has this type's static lengths.
    fn fits(&self, shape: &[u64]) -> bool {
        self.shape.len() == shape.len()
            && self
                .shape
                .iter()
                .zip(shape)
                .all(|(s, &n)| s.is_none_or(|s| s == n))
    }
}

/// A compiled function: one reference to a `PtFunction`, and its argument types.
struct LlvmFunction {
    api: &'static PtFunctionApi,
    function: NonNull<PtFunction>,
    inputs: Vec<ArgType>,
    outputs: Vec<ArgType>,
}

// SAFETY: a `PtFunction` is immutable and may be shared between threads (the C API's
// contract); calls go through sessions, which we never share.
unsafe impl Send for LlvmFunction {}
// SAFETY: as above.
unsafe impl Sync for LlvmFunction {}

impl LlvmFunction {
    /// Take over the reference `function` (a `PtFunction*` from `program.c_function()`)
    /// with the table `api` (`program.c_api_table()`).
    ///
    /// # Safety
    /// `api` is the address of a `PtFunctionApi` that lives as long as the process (the
    /// extension's static table), and `function` a live `PtFunction*` whose reference
    /// we are given. If the versions don't match, the reference is leaked: we can't
    /// release it with a table we don't understand.
    unsafe fn from_raw(function: usize, api: usize) -> Result<Self> {
        let api = api as *const PtFunctionApi;
        ensure!(!api.is_null(), "null PtFunctionApi");
        let function = NonNull::new(function as *mut PtFunction).context("null PtFunction")?;
        // SAFETY: every version of the table starts with the two versions.
        let (abi, version) = unsafe { ((*api).abi_version, (*api).api_version) };
        ensure!(
            abi == PT_ABI_VERSION,
            "pytensor_llvm has ABI version {abi}, nutpie supports {PT_ABI_VERSION}"
        );
        ensure!(
            version >= PT_MIN_API_VERSION,
            "pytensor_llvm has C API version {version}, nutpie needs at least \
             {PT_MIN_API_VERSION}: update pytensor"
        );
        // SAFETY: the versions say the table has every entry we use; it is static.
        let api: &'static PtFunctionApi = unsafe { &*api };
        let mut f = LlvmFunction {
            api,
            function,
            inputs: vec![],
            outputs: vec![],
        };
        // SAFETY: `function` is live (we hold a reference).
        unsafe {
            let n_in = (api.n_inputs)(function.as_ptr());
            let n_out = (api.n_outputs)(function.as_ptr());
            f.inputs = (0..n_in)
                .map(|k| f.arg_type(api.input_type, k))
                .collect::<Result<_>>()?;
            f.outputs = (0..n_out)
                .map(|k| f.arg_type(api.output_type, k))
                .collect::<Result<_>>()?;
        }
        Ok(f)
    }

    /// SAFETY: `get` is `input_type` or `output_type` of our table.
    unsafe fn arg_type(
        &self,
        get: unsafe extern "C" fn(*const PtFunction, usize, *mut PtTypeInfo) -> i32,
        k: usize,
    ) -> Result<ArgType> {
        let mut info = PtTypeInfo {
            dtype: 0,
            ndim: 0,
            static_shape: std::ptr::null(),
        };
        // SAFETY: `function` is live and `info` writable.
        ensure!(
            unsafe { get(self.function.as_ptr(), k, &mut info) } == 0,
            "no argument {k}"
        );
        let ndim = usize::try_from(info.ndim).context("negative ndim")?;
        let shape = match ndim {
            0 => vec![],
            // SAFETY: `static_shape` has `ndim` entries while the function is alive.
            _ => unsafe { std::slice::from_raw_parts(info.static_shape, ndim) }
                .iter()
                .map(|&n| u64::try_from(n).ok())
                .collect(),
        };
        Ok(ArgType {
            dtype: DType::from_code(info.dtype)?,
            shape,
        })
    }
}

impl Drop for LlvmFunction {
    fn drop(&mut self) {
        // SAFETY: we release the one reference we hold.
        unsafe { (self.api.function_decref)(self.function.as_ptr()) }
    }
}

/// A failed call of a compiled function.
#[derive(Debug, Error)]
#[error("{message} (pytensor_llvm error code {code})")]
pub struct CallError {
    code: i32,
    message: String,
}

/// One session of a function: the memory and context of its calls. Used by one thread.
struct Session {
    function: Arc<LlvmFunction>,
    session: NonNull<PtSession>,
}

impl Session {
    fn new(function: Arc<LlvmFunction>, parallel: bool) -> Result<Self> {
        // SAFETY: the function is live; the session keeps its own reference.
        let session = unsafe { (function.api.session_new)(function.function.as_ptr()) };
        let session = NonNull::new(session).context("pytensor_llvm: session_new failed")?;
        // SAFETY: the new session is ours.
        unsafe { (function.api.set_parallel)(session.as_ptr(), parallel as i32) };
        Ok(Session { function, session })
    }

    fn seed(&mut self, seed: u64) {
        // SAFETY: the session is live and only used by us.
        unsafe { (self.function.api.seed)(self.session.as_ptr(), seed) }
    }

    /// Run the function.
    ///
    /// # Safety
    /// The arrays describe memory that exists for the duration of the call: inputs
    /// readable and not written, outputs writable and used by nobody else.
    unsafe fn call(
        &mut self,
        inputs: &[PtArray],
        outputs: &mut [PtArray],
    ) -> Result<(), CallError> {
        debug_assert_eq!(inputs.len(), self.function.inputs.len());
        debug_assert_eq!(outputs.len(), self.function.outputs.len());
        let api = self.function.api;
        // SAFETY: the session is live and ours; the arrays per this function's contract.
        let code =
            unsafe { (api.call)(self.session.as_ptr(), inputs.as_ptr(), outputs.as_mut_ptr()) };
        if code == 0 {
            return Ok(());
        }
        // SAFETY: valid until the next call on the session.
        let message = unsafe { CStr::from_ptr((api.last_error)(self.session.as_ptr())) }
            .to_string_lossy()
            .into_owned();
        Err(CallError { code, message })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: freed once; nothing uses it afterwards.
        unsafe { (self.function.api.session_free)(self.session.as_ptr()) }
    }
}

/// The header of an array with `ndim` axes, pointing to `shape` and `strides`, which
/// must outlive every use of the header.
fn header(dtype: DType, data: *mut u8, shape: &mut [i64], strides: &mut [i64]) -> PtArray {
    PtArray {
        data,
        shape: shape.as_mut_ptr(),
        strides: strides.as_mut_ptr(),
        owner: std::ptr::null_mut(),
        ndim: shape.len() as i32,
        dtype: dtype.code(),
        flags: 0,
    }
}

/// C-contiguous strides in bytes.
fn c_strides(shape: &[i64], itemsize: usize) -> Vec<i64> {
    let mut strides = vec![0i64; shape.len()];
    let mut acc = itemsize as i64;
    for d in (0..shape.len()).rev() {
        strides[d] = acc;
        acc *= shape[d].max(1);
    }
    strides
}

// ------------------------------------------------------------------ inputs

/// A copy of the value of a shared variable: C-contiguous, aligned to 8 bytes.
struct SharedArray {
    dtype: DType,
    data: Vec<u64>,
    shape: Vec<i64>,
}

impl SharedArray {
    fn new(array: &Bound<PyUntypedArray>, name: &str) -> Result<Self> {
        let descr = array.dtype();
        let kind = descr.kind() as char;
        let itemsize = descr.itemsize();
        let dtype = [
            DType::F64,
            DType::F32,
            DType::I64,
            DType::I32,
            DType::I16,
            DType::I8,
            DType::U8,
            DType::Bool,
            DType::U16,
            DType::U32,
            DType::U64,
        ]
        .into_iter()
        .find(|d| d.numpy() == (kind, itemsize))
        .with_context(|| format!("shared variable {name}: unsupported dtype {descr}"))?;
        ensure!(
            array.is_c_contiguous(),
            "shared variable {name}: the array must be C-contiguous"
        );
        let nbytes = array.len() * itemsize;
        let mut data = vec![0u64; nbytes.div_ceil(8)];
        // SAFETY: the array object is live (we hold it), C-contiguous with `len` items
        // of `itemsize` bytes; we copy them into our buffer of at least that size.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (*array.as_array_ptr()).fields.data as *const u8,
                data.as_mut_ptr() as *mut u8,
                nbytes,
            )
        };
        Ok(SharedArray {
            dtype,
            data,
            shape: array.shape().iter().map(|&n| n as i64).collect(),
        })
    }
}

/// What an input of a compiled function is.
#[derive(Clone, Copy)]
enum Input {
    /// the unconstrained point
    Point,
    /// a shared variable (index into the model's `shared`)
    Shared(usize),
}

/// The inputs of a function, checked against its types.
fn check_inputs(
    what: &str,
    function: &LlvmFunction,
    inputs: &[Input],
    shared: &[SharedArray],
    dim: usize,
) -> Result<()> {
    ensure!(
        inputs.len() == function.inputs.len(),
        "{what}: the function has {} inputs, got {}",
        function.inputs.len(),
        inputs.len()
    );
    for (k, (input, t)) in inputs.iter().zip(&function.inputs).enumerate() {
        let (dtype, shape) = match *input {
            Input::Point => (DType::F64, vec![dim as u64]),
            Input::Shared(i) => (
                shared[i].dtype,
                shared[i].shape.iter().map(|&n| n as u64).collect(),
            ),
        };
        ensure!(
            t.dtype == dtype && t.fits(&shape),
            "{what}: input {k} has type {t:?}, but the value has dtype {dtype:?} and shape \
             {shape:?}"
        );
    }
    Ok(())
}

/// The input headers of a function's calls, and the shape and strides they point to.
/// The point's data is filled in by each call; shared values point into the model.
struct InputHeaders {
    headers: Vec<PtArray>,
    /// position of the point in `headers`
    point: Vec<usize>,
    _shapes: Vec<Box<[i64]>>,
}

impl InputHeaders {
    fn new(inputs: &[Input], shared: &[SharedArray], dim: usize) -> Self {
        let mut shapes = vec![];
        let mut headers = vec![];
        let mut point = vec![];
        for (k, input) in inputs.iter().enumerate() {
            let (dtype, data, shape) = match *input {
                Input::Point => {
                    point.push(k);
                    (DType::F64, std::ptr::null_mut(), vec![dim as i64])
                }
                Input::Shared(i) => {
                    let a = &shared[i];
                    // The runtime never writes to inputs.
                    (a.dtype, a.data.as_ptr() as *mut u8, a.shape.clone())
                }
            };
            let mut strides = c_strides(&shape, dtype.itemsize()).into_boxed_slice();
            let mut shape = shape.into_boxed_slice();
            headers.push(header(dtype, data, &mut shape, &mut strides));
            shapes.push(shape);
            shapes.push(strides);
        }
        InputHeaders {
            headers,
            point,
            _shapes: shapes,
        }
    }

    fn set_point(&mut self, position: &[f64]) {
        for &k in &self.point {
            self.headers[k].data = position.as_ptr() as *mut u8;
        }
    }
}

// ------------------------------------------------------------------ the model

/// A PyMC model compiled by PyTensor's LLVM backend.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub(crate) struct PyMcLlvmModel {
    dim: usize,
    logp: Arc<LlvmFunction>,
    logp_inputs: Arc<Vec<Input>>,
    expand: Arc<LlvmFunction>,
    expand_inputs: Arc<Vec<Input>>,
    /// shape of each expand output (its variable's)
    expand_shapes: Arc<Vec<Vec<i64>>>,
    shared: Arc<Vec<SharedArray>>,
    /// may a call run parallel loops on pytensor_llvm's thread pool?
    parallel: bool,
    init_func: Arc<Py<PyAny>>,
    transform_adapter: Option<PyTransformAdapt>,
    variables: Arc<Vec<PyVariable>>,
    dim_sizes: HashMap<String, u64>,
    coords: HashMap<String, Value>,
    unconstrained_names: Option<Vec<String>>,
}

/// The inputs of a function as Python passes them: None for the point, else the key
/// of a shared variable.
fn inputs_from_keys(
    keys: Vec<Option<String>>,
    index: &HashMap<String, usize>,
) -> Result<Vec<Input>> {
    keys.into_iter()
        .map(|key| match key {
            None => Ok(Input::Point),
            Some(key) => index
                .get(&key)
                .map(|&i| Input::Shared(i))
                .ok_or_else(|| anyhow!("unknown shared variable key {key}")),
        })
        .collect()
}

#[pymethods]
impl PyMcLlvmModel {
    /// `logp` and `expand`: `(c_function(), c_api_table())` of the compiled programs;
    /// we take over the function references. `*_inputs`: per input of the function,
    /// None for the point or the key of a shared variable in `shared`. The outputs of
    /// `expand` are the values of `variables`, in order.
    #[new]
    #[pyo3(signature = (logp, logp_inputs, expand, expand_inputs, shared, variables, dim, dim_sizes, coords, init_func, parallel=false, transform_adapter=None, unconstrained_names=None))]
    #[allow(clippy::too_many_arguments)]
    fn new<'py>(
        py: Python<'py>,
        logp: (usize, usize),
        logp_inputs: Vec<Option<String>>,
        expand: (usize, usize),
        expand_inputs: Vec<Option<String>>,
        shared: Bound<'py, PyDict>,
        variables: Vec<PyVariable>,
        dim: usize,
        dim_sizes: Py<PyDict>,
        coords: Py<PyDict>,
        init_func: Py<PyAny>,
        parallel: bool,
        transform_adapter: Option<Py<PyAny>>,
        unconstrained_names: Option<Vec<String>>,
    ) -> Result<Self> {
        // Take over the references first, so they are released on every error below.
        // SAFETY: Python hands us new references from `c_function()` with the table
        // of the extension that made them (`c_api_table()`), which is static.
        let logp =
            Arc::new(unsafe { LlvmFunction::from_raw(logp.0, logp.1) }.context("logp function")?);
        // SAFETY: as above.
        let expand = Arc::new(
            unsafe { LlvmFunction::from_raw(expand.0, expand.1) }.context("expand function")?,
        );

        let mut index = HashMap::new();
        let mut arrays = vec![];
        for (key, value) in shared.iter() {
            let key: String = key
                .extract()
                .context("shared variable key is not a string")?;
            let value = value
                .cast_into::<PyUntypedArray>()
                .map_err(|_| anyhow!("shared variable {key} is not a numpy array"))?;
            arrays.push(SharedArray::new(&value, &key)?);
            index.insert(key, arrays.len() - 1);
        }
        let logp_inputs = inputs_from_keys(logp_inputs, &index)?;
        let expand_inputs = inputs_from_keys(expand_inputs, &index)?;
        check_inputs("logp", &logp, &logp_inputs, &arrays, dim)?;
        check_inputs("expand", &expand, &expand_inputs, &arrays, dim)?;

        ensure!(
            logp.outputs.len() == 2
                && logp.outputs[0].dtype == DType::F64
                && logp.outputs[0].fits(&[])
                && logp.outputs[1].dtype == DType::F64
                && logp.outputs[1].fits(&[dim as u64]),
            "logp: expected outputs logp (float64, scalar) and gradient (float64, ({dim},)), \
             got {:?}",
            logp.outputs
        );
        ensure!(
            expand.outputs.len() == variables.len(),
            "expand: {} outputs for {} variables",
            expand.outputs.len(),
            variables.len()
        );
        let mut expand_shapes = vec![];
        for (t, var) in expand.outputs.iter().zip(&variables) {
            let shape = var.shape.as_slice();
            ensure!(
                t.fits(shape) && t.dtype.item_type() == *var.item_type.as_inner(),
                "expand: the output for {} has type {t:?}, the variable has shape {shape:?} \
                 and item type {:?}",
                var.name,
                var.item_type.as_inner()
            );
            expand_shapes.push(shape.iter().map(|&n| n as i64).collect());
        }

        let dim_sizes = dim_sizes
            .bind(py)
            .iter()
            .map(|(key, value)| {
                let key: String = key.extract().context("Dimension key is not a string")?;
                let value: u64 = value
                    .extract()
                    .context("Dimension size value is not an integer")?;
                Ok((key, value))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let coords = coords
            .bind(py)
            .iter()
            .map(|(key, value)| {
                let key: String = key.extract().context("Coordinate key is not a string")?;
                let value: PyValue = value
                    .extract()
                    .with_context(|| format!("Coordinate {} value has unsupported type", key))?;
                Ok((key, value.into_value()))
            })
            .collect::<Result<HashMap<_, _>>>()?;

        Ok(Self {
            dim,
            logp,
            logp_inputs: Arc::new(logp_inputs),
            expand,
            expand_inputs: Arc::new(expand_inputs),
            expand_shapes: Arc::new(expand_shapes),
            shared: Arc::new(arrays),
            parallel,
            init_func: init_func.into(),
            transform_adapter: transform_adapter.map(PyTransformAdapt::new),
            variables: Arc::new(variables),
            dim_sizes,
            coords,
            unconstrained_names,
        })
    }
}

impl Model for PyMcLlvmModel {
    type Math = CpuMath<LlvmDensity>;

    fn math<R: Rng + ?Sized>(self: Arc<Self>, rng: &mut R) -> Result<Self::Math> {
        Ok(CpuMath::new(LlvmDensity::new(self, rng)?))
    }

    fn init_position<R: rand::Rng + ?Sized>(
        &self,
        rng: &mut R,
        chain_id: u64,
        position: &mut [f64],
    ) -> Result<(), InitPositionError> {
        Ok(call_init_point_func(
            &self.init_func,
            rng.next_u64(),
            chain_id,
            position,
        )?)
    }
}

// ------------------------------------------------------------------ one chain's density

/// The output headers of a function and the shapes and strides they point to.
struct OutputHeaders {
    headers: Vec<PtArray>,
    _shapes: Vec<Box<[i64]>>,
}

impl OutputHeaders {
    fn new(types: &[ArgType], shapes: &[Vec<i64>]) -> Self {
        let mut storage = vec![];
        let headers = types
            .iter()
            .zip(shapes)
            .map(|(t, shape)| {
                let mut strides = c_strides(shape, t.dtype.itemsize()).into_boxed_slice();
                let mut shape = shape.clone().into_boxed_slice();
                let h = header(t.dtype, std::ptr::null_mut(), &mut shape, &mut strides);
                storage.push(shape);
                storage.push(strides);
                h
            })
            .collect();
        OutputHeaders {
            headers,
            _shapes: storage,
        }
    }
}

/// The density of one chain: a session of each function.
pub struct LlvmDensity {
    model: Arc<PyMcLlvmModel>,
    logp: Session,
    logp_inputs: InputHeaders,
    logp_outputs: OutputHeaders,
    expand: Session,
    expand_inputs: InputHeaders,
    expand_outputs: OutputHeaders,
    flow: Option<FlowAdapter>,
}

impl LlvmDensity {
    fn new<R: Rng + ?Sized>(model: Arc<PyMcLlvmModel>, rng: &mut R) -> Result<Self> {
        let mut logp = Session::new(model.logp.clone(), model.parallel)?;
        // (logp shouldn't draw random numbers, but if it does, from the chain's stream)
        logp.seed(rng.next_u64());
        let expand = Session::new(model.expand.clone(), model.parallel)?;
        let dim = model.dim;
        Ok(LlvmDensity {
            logp_inputs: InputHeaders::new(&model.logp_inputs, &model.shared, dim),
            logp_outputs: OutputHeaders::new(&model.logp.outputs, &[vec![], vec![dim as i64]]),
            expand_inputs: InputHeaders::new(&model.expand_inputs, &model.shared, dim),
            expand_outputs: OutputHeaders::new(&model.expand.outputs, &model.expand_shapes),
            flow: model.transform_adapter.clone().map(FlowAdapter::new),
            logp,
            expand,
            model,
        })
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, LlvmLogpError> {
        assert!(position.len() == self.model.dim);
        assert!(gradient.len() == self.model.dim);
        let mut logp = 0f64;
        self.logp_inputs.set_point(position);
        let outputs = &mut self.logp_outputs.headers;
        outputs[0].data = (&mut logp as *mut f64).cast();
        outputs[1].data = gradient.as_mut_ptr().cast();
        // SAFETY: the point and shared values are readable for the call, the logp
        // and gradient writable and ours.
        let result = unsafe { self.logp.call(&self.logp_inputs.headers, outputs) };
        // (no dangling pointers in the headers between calls)
        outputs[0].data = std::ptr::null_mut();
        outputs[1].data = std::ptr::null_mut();
        result?;
        if !logp.is_finite() {
            return Err(LlvmLogpError::BadLogp(logp));
        }
        if !gradient.iter().all(|g| g.is_finite()) {
            return Err(LlvmLogpError::BadGradient);
        }
        Ok(logp)
    }
}

/// The memory of an expand output, written by the call and taken as the trace value.
enum OutputValue {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    Bool(Vec<bool>),
    /// any other integer dtype: its bytes (8-byte aligned), converted to i64
    Other(DType, Vec<u64>),
}

impl OutputValue {
    fn new(dtype: DType, n: usize) -> Self {
        match dtype {
            DType::F64 => Self::F64(vec![0.; n]),
            DType::F32 => Self::F32(vec![0.; n]),
            DType::I64 => Self::I64(vec![0; n]),
            DType::U64 => Self::U64(vec![0; n]),
            // The C API's booleans are one byte, 0 or 1: valid `bool`s.
            DType::Bool => Self::Bool(vec![false; n]),
            _ => Self::Other(dtype, vec![0; (n * dtype.itemsize()).div_ceil(8)]),
        }
    }

    fn data(&mut self) -> *mut u8 {
        match self {
            Self::F64(v) => v.as_mut_ptr().cast(),
            Self::F32(v) => v.as_mut_ptr().cast(),
            Self::I64(v) => v.as_mut_ptr().cast(),
            Self::U64(v) => v.as_mut_ptr().cast(),
            Self::Bool(v) => v.as_mut_ptr().cast(),
            Self::Other(_, v) => v.as_mut_ptr().cast(),
        }
    }

    fn into_value(self, n: usize) -> Value {
        match self {
            Self::F64(v) => Value::F64(v),
            Self::F32(v) => Value::F32(v),
            Self::I64(v) => Value::I64(v),
            Self::U64(v) => Value::U64(v),
            Self::Bool(v) => Value::Bool(v),
            Self::Other(dtype, v) => {
                // SAFETY: `n` items of `dtype` were written to the start of `v`, which
                // is aligned to 8 bytes.
                let values: Vec<i64> = unsafe {
                    let p = v.as_ptr();
                    match dtype {
                        DType::I32 => std::slice::from_raw_parts(p as *const i32, n)
                            .iter()
                            .map(|&x| x as i64)
                            .collect(),
                        DType::I16 => std::slice::from_raw_parts(p as *const i16, n)
                            .iter()
                            .map(|&x| x as i64)
                            .collect(),
                        DType::I8 => std::slice::from_raw_parts(p as *const i8, n)
                            .iter()
                            .map(|&x| x as i64)
                            .collect(),
                        DType::U32 => std::slice::from_raw_parts(p as *const u32, n)
                            .iter()
                            .map(|&x| x as i64)
                            .collect(),
                        DType::U16 => std::slice::from_raw_parts(p as *const u16, n)
                            .iter()
                            .map(|&x| x as i64)
                            .collect(),
                        DType::U8 => std::slice::from_raw_parts(p, n)
                            .iter()
                            .map(|&x| x as i64)
                            .collect(),
                        _ => unreachable!("{dtype:?} is stored directly"),
                    }
                };
                Value::I64(values)
            }
        }
    }
}

#[derive(Debug, Error)]
pub enum LlvmLogpError {
    #[error("{0}")]
    Call(#[from] CallError),
    #[error("Bad logp value: {0}")]
    BadLogp(f64),
    #[error("The gradient is not finite")]
    BadGradient,
    #[error(transparent)]
    Anyhow(#[from] anyhow::Error),
}

impl LogpError for LlvmLogpError {
    fn is_recoverable(&self) -> bool {
        match self {
            // A failure of the computation at this point (a CheckAndRaise, a singular
            // matrix...) is a divergence; an internal error or arguments that don't
            // fit the function are bugs.
            Self::Call(e) => !matches!(e.code, PT_ERR_RUNTIME | PT_ERR_ARGUMENT),
            Self::BadLogp(_) | Self::BadGradient => true,
            Self::Anyhow(_) => false,
        }
    }
}

impl HasDims for LlvmDensity {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        self.model.dim_sizes.clone()
    }

    fn coords(&self) -> HashMap<String, Value> {
        self.model.coords.clone()
    }
}

impl HasVariables for LlvmDensity {
    fn variables(&self) -> &[PyVariable] {
        &self.model.variables
    }
}

impl CpuLogpFunc for LlvmDensity {
    type LogpError = LlvmLogpError;
    type FlowParameters = Py<PyAny>;
    type ExpandedVector = ExpandedVector;

    fn dim(&self) -> usize {
        self.model.dim
    }

    fn vector_coord(&self) -> Option<Value> {
        self.model.unconstrained_names.clone().map(Value::Strings)
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpError> {
        LlvmDensity::logp(self, position, gradient)
    }

    fn expand_vector<R>(
        &mut self,
        rng: &mut R,
        array: &[f64],
    ) -> std::result::Result<Self::ExpandedVector, nuts_rs::CpuMathError>
    where
        R: rand::Rng + ?Sized,
    {
        assert!(array.len() == self.model.dim);
        // Random draws of the expansion come from the chain's stream.
        self.expand.seed(rng.next_u64());
        self.expand_inputs.set_point(array);
        let sizes: Vec<usize> = self
            .model
            .variables
            .iter()
            .map(|var| var.num_elements)
            .collect();
        let mut values: Vec<OutputValue> = self
            .model
            .expand
            .outputs
            .iter()
            .zip(&sizes)
            .map(|(t, &n)| OutputValue::new(t.dtype, n))
            .collect();
        let outputs = &mut self.expand_outputs.headers;
        for (h, v) in outputs.iter_mut().zip(values.iter_mut()) {
            h.data = v.data();
        }
        // SAFETY: the point and shared values are readable for the call; every output
        // is a fresh buffer of its variable's size.
        let result = unsafe { self.expand.call(&self.expand_inputs.headers, outputs) };
        for h in outputs.iter_mut() {
            h.data = std::ptr::null_mut();
        }
        result.map_err(|e| nuts_rs::CpuMathError::ExpandError(e.to_string()))?;
        Ok(ExpandedVector(
            values
                .into_iter()
                .zip(sizes)
                .map(|(v, n)| Some(v.into_value(n)))
                .collect(),
        ))
    }

    fn inv_transform_normalize(
        &mut self,
        params: &Py<PyAny>,
        untransformed_position: &[f64],
        untransformed_gradient: &[f64],
        transformed_position: &mut [f64],
        transformed_gradient: &mut [f64],
    ) -> std::result::Result<f64, Self::LogpError> {
        let flow = self.flow.as_mut().ok_or_else(no_adapter)?;
        Ok(flow.inv_transform_normalize(
            params,
            untransformed_position,
            untransformed_gradient,
            transformed_position,
            transformed_gradient,
        )?)
    }

    fn init_from_transformed_position(
        &mut self,
        params: &Py<PyAny>,
        untransformed_position: &mut [f64],
        untransformed_gradient: &mut [f64],
        transformed_position: &[f64],
        transformed_gradient: &mut [f64],
        clip: Option<f64>,
    ) -> std::result::Result<(f64, f64), Self::LogpError> {
        let mut flow = self.flow.take().ok_or_else(no_adapter)?;
        let result = flow.init_from_transformed_position(
            params,
            untransformed_position,
            untransformed_gradient,
            transformed_position,
            transformed_gradient,
            clip,
            |position, gradient| self.logp(position, gradient),
        );
        self.flow = Some(flow);
        result
    }

    fn init_from_untransformed_position(
        &mut self,
        params: &Py<PyAny>,
        untransformed_position: &[f64],
        untransformed_gradient: &mut [f64],
        transformed_position: &mut [f64],
        transformed_gradient: &mut [f64],
        clip: Option<f64>,
    ) -> std::result::Result<(f64, f64), Self::LogpError> {
        let mut flow = self.flow.take().ok_or_else(no_adapter)?;
        let result = flow.init_from_untransformed_position(
            params,
            untransformed_position,
            untransformed_gradient,
            transformed_position,
            transformed_gradient,
            clip,
            |position, gradient| self.logp(position, gradient),
        );
        self.flow = Some(flow);
        result
    }

    fn update_transformation<'a, R: rand::Rng + ?Sized>(
        &'a mut self,
        rng: &mut R,
        untransformed_positions: impl ExactSizeIterator<Item = &'a [f64]>,
        untransformed_gradients: impl ExactSizeIterator<Item = &'a [f64]>,
        untransformed_logp: impl ExactSizeIterator<Item = &'a f64>,
        params: &'a mut Py<PyAny>,
    ) -> std::result::Result<(), Self::LogpError> {
        let flow = self.flow.as_mut().ok_or_else(no_adapter)?;
        Ok(flow.update_transformation(
            rng,
            untransformed_positions,
            untransformed_gradients,
            untransformed_logp,
            params,
        )?)
    }

    fn init_transformation<R: rand::Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        untransformed_position: &[f64],
        untransformed_gradient: &[f64],
        chain: u64,
    ) -> std::result::Result<Py<PyAny>, Self::LogpError> {
        let flow = self.flow.as_mut().ok_or_else(no_adapter)?;
        Ok(flow.init_transformation(rng, untransformed_position, untransformed_gradient, chain)?)
    }

    fn new_transformation<R: rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        _dim: usize,
        _chain: u64,
    ) -> std::result::Result<Self::FlowParameters, Self::LogpError> {
        Python::attach(|py| {
            let params = PyNone::get(py);
            Ok(params.unbind().into())
        })
    }

    fn transformation_id(&self, params: &Py<PyAny>) -> std::result::Result<i64, Self::LogpError> {
        let flow = self.flow.as_ref().ok_or_else(no_adapter)?;
        Ok(flow.transformation_id(params)?)
    }
}
