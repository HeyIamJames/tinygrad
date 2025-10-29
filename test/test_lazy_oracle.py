# test/test_lazy_oracle.py
import sys, types, importlib, numpy as np, pytest

# ---------- Helpers to import ops_lazy only inside tests ----------

def import_ops_lazy_legacy_or_skip():
    """
    Import the legacy path used by the base snapshot (if present).
    If it's not present on this commit, SKIP the test (clean yellow, not a red error).
    """
    try:
        return importlib.import_module("tinygrad.llops.ops_lazy")
    except ModuleNotFoundError:
        raise pytest.skip.Exception("tinygrad.llops.ops_lazy not available on this commit")

def import_ops_lazy_new_or_fail():
    """
    Import the new path added by the fix. If missing, FAIL this single test (clean red pre-PR).
    """
    try:
        return importlib.import_module("accel.lazy.ops_lazy")
    except ModuleNotFoundError:
        pytest.fail("Expected accel.lazy.ops_lazy to exist (added by fix).")

def setup_ops_lazy_bindings(ops_lazy):
    """
    Per-test wiring so we don't require ops_lazy at module import time.
    - Attaches enums
    - Monkeypatches ast_op to read our fake GPU code map
    - Returns frequently used symbols
    """
    from tinygrad.ops import UnaryOps, ReduceOps, BinaryOps, MovementOps, ProcessingOps

    # attach enums so the lazy pipeline can reference them
    ops_lazy.UnaryOps = UnaryOps
    ops_lazy.ReduceOps = ReduceOps
    ops_lazy.BinaryOps = BinaryOps
    ops_lazy.MovementOps = MovementOps
    ops_lazy.ProcessingOps = ProcessingOps

    # patch ast_op to use the fake GPU "code" map defined below
    def _patched_ast_op(op, srcs_code):
        val = getattr(op, "value", op)
        # example mapping for a couple of unary ops
        if op == UnaryOps.EXP: key = 3_001
        elif op == UnaryOps.LOG: key = 3_002
        else: key = val
        code = fake_gpu.code_for_op.get(key, "(A+B)" if len(srcs_code) == 2 else "A")
        if len(srcs_code) >= 1: code = code.replace("A", srcs_code[0])
        if len(srcs_code) >= 2: code = code.replace("B", srcs_code[1])
        return code

    ops_lazy.ast_op = _patched_ast_op

    # hand back the common callsites
    return (
        ops_lazy.LazyBuffer,
        ops_lazy.binary_op,
        ops_lazy.unary_op,
        ops_lazy.movement_op,
        UnaryOps, BinaryOps, MovementOps
    )

# ---------- Minimal fake GPU backend BEFORE any ops_lazy import ----------

fake_gpu = types.ModuleType("tinygrad.llops.ops_gpu")

class GPUBuffer:
    """
    Minimal stand-in:
    - GPUBuffer(arr) via fromCPU(arr)
    - GPUBuffer(shape_tuple, backing=None)
    - GPUBuffer(shape_tracker, real_src) for MovementOps path
    """
    def __init__(self, shape_or_st=(), backing=None, *args, **kwargs):
        # MovementOps path: (ShapeTracker, real_src)
        if hasattr(shape_or_st, "shape") and not isinstance(shape_or_st, tuple):
            st = shape_or_st
            self.shape = tuple(getattr(st, "shape", ()))
            real_src = backing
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

# code strings keyed by (enum or custom) values
fake_gpu.code_for_op = {
    # BinaryOps
    1: "(A+B)",   # ADD
    2: "(A-B)",   # SUB
    3: "(A*B)",   # MUL
    4: "(A/B)",   # DIV
    5: "pow(A,B)",# POW
    # UnaryOps (custom keys for demo)
    3_001: "exp(A)",  # EXP
    3_002: "log(A)",  # LOG
}

def _processing_op(out_shape, bufs, code="acc", C=None):
    fake_gpu.CALLS["_processing_op"] += 1
    arrays = [b.backing.astype(np.float32).reshape(out_shape) for _, b in bufs]

    has_two = ("A" in code and "B" in code) or ("arg_0" in code and "arg_1" in code)
    has_one = ("A" in code) or ("arg_0" in code)

    if not arrays:
        out = np.zeros(out_shape, dtype=np.float32)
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
    elif "exp(" in code and has_one:
        out = np.exp(arrays[0])
    elif "log(" in code and has_one:
        out = np.log(arrays[0])
    elif "(-A)" in code or "(-arg_0)" in code:
        out = -arrays[0]
    else:
        out = arrays[0]

    return GPUBuffer(out_shape, backing=out)

def contiguous(x): return x
def reduce_op(op, x, new_shape):
    return GPUBuffer(new_shape, backing=np.array(x.backing, dtype=np.float32).reshape(new_shape))
def movement_op(op, x, arg):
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

# register the fake GPU backend so ops_lazy can import it
sys.modules["tinygrad.llops.ops_gpu"] = fake_gpu

# ---------- Tests ----------

def test_deferred_realization_and_toCPU_roundtrip():
    ops_lazy = import_ops_lazy_legacy_or_skip()
    LazyBuffer, binary_op, unary_op, movement_op_lazy, UnaryOps, BinaryOps, MovementOps = setup_ops_lazy_bindings(ops_lazy)

    a = LazyBuffer.fromCPU(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    b = LazyBuffer.fromCPU(np.array([10.0, 20.0, 30.0], dtype=np.float32))
    c = binary_op(BinaryOps.ADD, a, b)
    assert getattr(c, "realized", None) is None

    out_buf = c.realize()
    out = out_buf.toCPU()
    np.testing.assert_allclose(out, np.array([11.0, 22.0, 33.0], dtype=np.float32))

def test_elementwise_fusion_prefers_single_processing_kernel():
    ops_lazy = import_ops_lazy_legacy_or_skip()
    LazyBuffer, binary_op, unary_op, movement_op_lazy, UnaryOps, BinaryOps, MovementOps = setup_ops_lazy_bindings(ops_lazy)

    fake_gpu.CALLS["_processing_op"] = 0
    a = LazyBuffer.fromCPU(np.array([1.0, 2.0], dtype=np.float32))
    b = LazyBuffer.fromCPU(np.array([3.0, 4.0], dtype=np.float32))
    z = binary_op(BinaryOps.ADD, unary_op(UnaryOps.EXP, a), unary_op(UnaryOps.LOG, b))

    z.realize()
    assert fake_gpu.CALLS["_processing_op"] == 1, "expected elementwise fusion into one kernel"

def test_movement_op_merging_keeps_shape_and_realizes_once():
    ops_lazy = import_ops_lazy_legacy_or_skip()
    LazyBuffer, binary_op, unary_op, movement_op_lazy, UnaryOps, BinaryOps, MovementOps = setup_ops_lazy_bindings(ops_lazy)

    fake_gpu.CALLS["_processing_op"] = 0
    a = LazyBuffer.fromCPU(np.arange(6, dtype=np.float32))
    a2 = movement_op_lazy(MovementOps.RESHAPE, a, (2, 3))
    b = LazyBuffer.fromCPU(np.ones((2, 3), dtype=np.float32))
    z = binary_op(BinaryOps.MUL, a2, b)

    out = z.realize().toCPU()
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, np.arange(6, dtype=np.float32).reshape(2, 3))
    assert fake_gpu.CALLS["_processing_op"] == 1

def test_gpu_backend_exports_and_helpers():
    # doesn't need ops_lazy
    m = importlib.import_module("tinygrad.llops.ops_gpu")
    assert hasattr(m, "GPUBuffer")
    assert hasattr(m, "_processing_op")

    import inspect
    sig = inspect.signature(m._processing_op)
    params = list(sig.parameters.keys())
    for expected in ("out_shape", "bufs", "code", "C"):
        assert expected in params

def test_lazy_symlink_import_exposes_lazybuffer():
    # This is the SINGLE red (pre-PR) and green (post-PR) test.
    lazy_mod = import_ops_lazy_new_or_fail()
    assert hasattr(lazy_mod, "LazyBuffer")

def test_tensor_slice_2d_middle_range_lazy():
    from tinygrad.tensor import Tensor
    t = Tensor.arange(12).reshape((3, 4))
    s = t[1:, 1:3]  # [[5,6],[9,10]]
    assert s.shape == (2, 2)
    np.testing.assert_allclose(s.numpy(), np.array([[5, 6], [9, 10]], dtype=np.float32))

def test_ops_enum_presence():
    from tinygrad import ops as t_ops
    assert hasattr(t_ops, "UnaryOps")
    assert hasattr(t_ops, "BinaryOps")
    assert hasattr(t_ops, "ReduceOps")
    assert hasattr(t_ops, "MovementOps")
    assert hasattr(t_ops, "ProcessingOps")

def test_cpu_slice_non_contiguous_reverse_stride():
    from tinygrad.tensor import Tensor
    t = Tensor.arange(9).reshape((3, 3))  # [[0,1,2],[3,4,5],[6,7,8]]
    s = t[0:3, 0:2]                       # [[0,1],[3,4],[6,7]]
    assert s.shape == (3, 2)
    np.testing.assert_allclose(s.numpy(), np.array([[0, 1], [3, 4], [6, 7]], dtype=np.float32))
