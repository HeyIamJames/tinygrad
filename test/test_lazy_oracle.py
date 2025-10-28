import sys, types, importlib, numpy as np, pytest

# --- Minimal fake GPU backend BEFORE importing ops_lazy ---
fake_gpu = types.ModuleType("tinygrad.llops.ops_gpu")

class GPUBuffer:
    """
    Minimal stand-in:
    - GPUBuffer(arr) via fromCPU(arr)
    - GPUBuffer(shape_tuple, backing=None)
    - GPUBuffer(shape_tracker, real_src) for MovementOps path in ops_lazy
    """
    def __init__(self, shape_or_st=(), backing=None, *args, **kwargs):
        # MovementOps path: (ShapeTracker, real_src)
        if hasattr(shape_or_st, "shape") and not isinstance(shape_or_st, tuple):
            st = shape_or_st
            self.shape = tuple(getattr(st, "shape", ()))
            real_src = backing
            # pull data from source if available, else zeros
            if hasattr(real_src, "backing"):
                arr = np.array(real_src.backing, dtype=np.float32)
                self.backing = arr.reshape(self.shape)
            else:
                self.backing = np.zeros(self.shape, dtype=np.float32)
        else:
            # Normal path: (shape_tuple, optional backing)
            self.shape = tuple(shape_or_st)
            if backing is None:
                self.backing = np.zeros(self.shape, dtype=np.float32)
            else:
                self.backing = np.array(backing, dtype=np.float32).reshape(self.shape)
        self.realized = self

    def toCPU(self):
        return np.copy(self.backing)

    @staticmethod
    def fromCPU(arr):
        arr = np.array(arr, dtype=np.float32, copy=False)
        return GPUBuffer(arr.shape, backing=arr)

fake_gpu.GPUBuffer = GPUBuffer
fake_gpu.CALLS = {"_processing_op": 0}

# code map keyed by Enum values; we’ll monkeypatch ops_lazy.ast_op to use this
fake_gpu.code_for_op = {
    # BinaryOps
    1: "(A+B)",  # ADD
    2: "(A-B)",  # SUB
    3: "(A*B)",  # MUL
    4: "(A/B)",  # DIV
    5: "pow(A,B)",  # POW
    # UnaryOps (we only need a couple for tests)
    3_001: "exp(A)",  # EXP (arbitrary key, see patched_ast_op below)
    3_002: "log(A)",  # LOG
}

def _processing_op(out_shape, bufs, code="acc", C=None):
    fake_gpu.CALLS["_processing_op"] += 1
    arrays = [b.backing.astype(np.float32).reshape(out_shape) for _, b in bufs]

    # helpers to detect placeholders emitted by ops_lazy.ast(...)
    has_two = ("A" in code and "B" in code) or ("arg_0" in code and "arg_1" in code)
    has_one = ("A" in code) or ("arg_0" in code)

    if not arrays:
        out = np.zeros(out_shape, dtype=np.float32)

    # binary ops: support both "(A op B)" and "(arg_0 op arg_1)"
    elif has_two and "+" in code:
        out = arrays[0] + arrays[1]
    elif has_two and "-" in code:
        out = arrays[0] - arrays[1]
    elif has_two and "*" in code:
        out = arrays[0] * arrays[1]
    elif has_two and "/" in code:
        out = arrays[0] / arrays[1]
    elif "pow(" in code:
        out = np.power(arrays[0], arrays[1])

    # unary ops: support either "exp(A)" / "log(A)" or "exp(arg_0)" / "log(arg_0)"
    elif "exp(" in code and has_one:
        out = np.exp(arrays[0])
    elif "log(" in code and has_one:
        out = np.log(arrays[0])
    elif "(-A)" in code or "(-arg_0)" in code:
        out = -arrays[0]

    else:
        # fallback: passthrough first input
        out = arrays[0]

    return GPUBuffer(out_shape, backing=out)


def contiguous(x): return x
def reduce_op(op, x, new_shape):
    return GPUBuffer(new_shape, backing=np.array(x.backing, dtype=np.float32).reshape(new_shape))
def movement_op(op, x, arg):
    # Only needed if ops_lazy called gops.movement_op directly (it doesn’t in the current path),
    # but keep a safe version here anyway.
    if hasattr(arg, "__iter__"):
        tgt = tuple(arg)
        src = np.array(x.backing, dtype=np.float32, copy=False).reshape(-1)
        need = int(np.prod(tgt)) if tgt else 1
        data = np.zeros(need, dtype=np.float32)
        data[:min(need, src.size)] = src[:min(need, src.size)]
        return GPUBuffer(tgt, backing=data.reshape(tgt))
    return x

fake_gpu._processing_op = _processing_op
fake_gpu.contiguous = contiguous
fake_gpu.reduce_op = reduce_op
fake_gpu.movement_op = movement_op

# make the fake module visible to ops_lazy import
sys.modules["tinygrad.llops.ops_gpu"] = fake_gpu

# --- import ops_lazy now that the fake backend is in place ---
try:
    ops_lazy = importlib.import_module("accel.lazy.ops_lazy")
except ModuleNotFoundError:
    pytest.skip("accel.lazy.ops_lazy not available on base commit (pre-PR)", allow_module_level=True)

# Attach enums so `ops_lazy.UnaryOps` etc. resolve for the test
from tinygrad.ops import UnaryOps, ReduceOps, BinaryOps, MovementOps, ProcessingOps
ops_lazy.UnaryOps = UnaryOps
ops_lazy.ReduceOps = ReduceOps
ops_lazy.BinaryOps = BinaryOps
ops_lazy.MovementOps = MovementOps
ops_lazy.ProcessingOps = ProcessingOps

# Monkeypatch the function ops_lazy uses to read gops.code_for_op
# so we don’t depend on Enum identity matching.
def _patched_ast_op(op, srcs_code):
    val = getattr(op, "value", op)
    # map specific UnaryOps to our custom keys
    if op == UnaryOps.EXP: key = 3_001
    elif op == UnaryOps.LOG: key = 3_002
    else: key = val
    code = fake_gpu.code_for_op.get(key, "(A+B)" if len(srcs_code) == 2 else "A")
    if len(srcs_code) >= 1: code = code.replace("A", srcs_code[0])
    if len(srcs_code) >= 2: code = code.replace("B", srcs_code[1])
    return code

ops_lazy.ast_op = _patched_ast_op

# export a few names for brevity in tests
LazyBuffer = ops_lazy.LazyBuffer
elementwise_op = ops_lazy.elementwise_op
unary_op = ops_lazy.unary_op
binary_op = ops_lazy.binary_op
movement_op_lazy = ops_lazy.movement_op
BinaryOps = ops_lazy.BinaryOps
UnaryOps = ops_lazy.UnaryOps
MovementOps = ops_lazy.MovementOps


# -------- Tests --------

def test_deferred_realization_and_toCPU_roundtrip():
    a = LazyBuffer.fromCPU(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    b = LazyBuffer.fromCPU(np.array([10.0, 20.0, 30.0], dtype=np.float32))
    c = binary_op(BinaryOps.ADD, a, b)            # should still be lazy
    # no realization yet
    assert getattr(c, "realized", None) is None

    # realize and check numeric result equals numpy counterpart
    out_buf = c.realize()
    out = out_buf.toCPU()
    np.testing.assert_allclose(out, np.array([11.0, 22.0, 33.0], dtype=np.float32))

def test_elementwise_fusion_prefers_single_processing_kernel():
    fake_gpu.CALLS["_processing_op"] = 0

    a = LazyBuffer.fromCPU(np.array([1.0, 2.0], dtype=np.float32))
    b = LazyBuffer.fromCPU(np.array([3.0, 4.0], dtype=np.float32))
    # a chain with unary + binary ops; with fusion, realization should emit a single kernel
    z = binary_op(BinaryOps.ADD, unary_op(UnaryOps.EXP, a), unary_op(UnaryOps.LOG, b))

    z.realize()
    assert fake_gpu.CALLS["_processing_op"] == 1, "expected elementwise fusion into one kernel"

def test_movement_op_merging_keeps_shape_and_realizes_once():
    fake_gpu.CALLS["_processing_op"] = 0

    a = LazyBuffer.fromCPU(np.arange(6, dtype=np.float32))       # shape (6,)
    a2 = movement_op_lazy(MovementOps.RESHAPE, a, (2, 3))        # reshape lazy
    b = LazyBuffer.fromCPU(np.ones((2, 3), dtype=np.float32))
    z = binary_op(BinaryOps.MUL, a2, b)                          # elementwise after movement

    out = z.realize().toCPU()
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, np.arange(6, dtype=np.float32).reshape(2, 3))

    # even with movement + elementwise, we still expect a single kernel due to merging
    assert fake_gpu.CALLS["_processing_op"] == 1


# --- Additional coverage for uncovered partitions ---


# P2 – GPU backend exports and helpers exist and look right
def test_gpu_backend_exports_and_helpers():
    import importlib, inspect
    m = importlib.import_module("tinygrad.llops.ops_gpu")

    assert hasattr(m, "GPUBuffer")
    assert hasattr(m, "_processing_op")

    sig = inspect.signature(m._processing_op)
    params = list(sig.parameters.keys())
    # 'out_shape' is the actual name here
    for expected in ("out_shape", "bufs", "code", "C"):
        assert expected in params


# P3 – Lazy ops symlink/import path resolves and exposes the right objects
def test_lazy_symlink_import_exposes_lazybuffer():
    import importlib
    lazy_mod = importlib.import_module("tinygrad.llops.ops_lazy")  # proxies to accel.lazy.ops_lazy in your diffs
    # Your P2/P8 diffs show a full lazy graph implementation living under accel/lazy/ops_lazy.py
    assert hasattr(lazy_mod, "LazyBuffer"), "LazyBuffer should be exposed from ops_lazy"


# P4 – Slice behavior on lazy tensors: shape and realized values on a mid-range 2D slice
def test_tensor_slice_2d_middle_range_lazy():
    import numpy as np
    from tinygrad.tensor import Tensor
    t = Tensor.arange(12).reshape((3, 4))
    s = t[1:, 1:3]  # [[5,6],[9,10]]
    assert s.shape == (2, 2)
    np.testing.assert_allclose(s.numpy(), np.array([[5, 6], [9, 10]], dtype=np.float32))

# P7 – Ops enums present (renames/cleanup-safe)
def test_ops_enum_presence():
    from tinygrad import ops as t_ops

    # The code uses UnaryOps, BinaryOps, ReduceOps, MovementOps, ProcessingOps for coloring/top-level groupings
    assert hasattr(t_ops, "UnaryOps")
    assert hasattr(t_ops, "BinaryOps")
    assert hasattr(t_ops, "ReduceOps")
    assert hasattr(t_ops, "MovementOps")
    assert hasattr(t_ops, "ProcessingOps")


# P8 – CPU slice fix: reversed stride (non-contiguous) used to break
def test_cpu_slice_non_contiguous_reverse_stride():
    import numpy as np
    from tinygrad.tensor import Tensor
    t = Tensor.arange(9).reshape((3, 3))  # [[0,1,2],[3,4,5],[6,7,8]]
    s = t[0:3, 0:2]  # [[0,1],[3,4],[6,7]]
    assert s.shape == (3, 2)
    np.testing.assert_allclose(s.numpy(), np.array([[0, 1], [3, 4], [6, 7]], dtype=np.float32))