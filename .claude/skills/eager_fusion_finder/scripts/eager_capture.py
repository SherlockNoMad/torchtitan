# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Capture one eager ``Trainer`` step for the fusion finder.

A recipe returns ``configure_capture(config, out_dir)``. The returned config builds
``FusionFinderTrainer``, which runs ``engine.forward_backward`` of step 5 under
``_CaptureMode``: every ATen op becomes one node of ``<out_dir>/graph.jsonl.gz``,
in the format that the GraphTrainer fusion finder's ``node_table.py`` and
``regions.py`` read, and runs under the profiler label ``<node>: <op> (<src>)`` so
that each kernel of step 5's trace is attributed to its node.

Each record also has:

- ``stack``: the repo frames (``torchtitan/``, ``torchtitan_recipes/``) that issued
  the op, outermost first, each ``[file, line, qualname, call]``; ``call`` numbers
  the function invocation, unique within the step;
- ``fwd``: for a backward op, the forward node that created the autograd node
  running it (matched by autograd sequence number, as make_fx does);
- ``issuer``: for a backward op, the Python that issued it (see ``_frames``).

A tensor first seen as an input (a parameter, a microbatch, a buffer) becomes a
``placeholder`` node; one that shares the storage of a known tensor aliases it.
"""

import dataclasses
import gzip
import json
import os
import sys
import threading
from collections import Counter
from typing import Any

import torch
import torchtitan
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._dtype_abbrs import dtype_abbrs
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.weak import WeakTensorKeyDictionary
from torchtitan.observability.profiler import KinetoTraceProfiler
from torchtitan.trainer import Trainer

# The earliest step the trace profiler can record after its 3 warmup steps; by
# then compiled helpers are compiled and the allocator has settled.
_PROFILE_STEP = 5
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(torchtitan.__file__)))
_REPO_PREFIXES = (
    os.path.join(_REPO, "torchtitan") + os.sep,
    os.path.join(_REPO, "torchtitan_recipes") + os.sep,
)
_CHECKPOINT_FILE = os.path.join("torch", "utils", "checkpoint.py")
_AUTOGRAD_GRAPH_FILE = os.path.join("torch", "autograd", "graph.py")
_AUTOGRAD_FUNCTION_FILE = os.path.join("torch", "autograd", "function.py")
_ENGINE_ENTRIES = ("_engine_run_backward",)
# Frames of the torch._disable_dynamo wrapper through which the engine is entered.
_TRANSPARENT_FRAMES = frozenset(
    {
        (os.path.join("torch", "_dynamo", "eval_frame.py"), "_fn"),
        (os.path.join("torch", "_compile.py"), "inner"),
    }
)
# BackwardCFunction's entry points into a custom autograd.Function's backward.
_FUNCTION_APPLY = ("apply", "apply_boxed")
_DISTRIBUTED_DIR = os.path.join("torch", "distributed", "")
_MONITORING_TOOL_ID = 4

# Size arguments typed int[] instead of SymInt[] in their schema (as in the
# GraphTrainer fusion finder's match_key).
_INT_LIST_SIZE_ARGS = frozenset(
    {
        ("aten::_fused_rms_norm", "normalized_shape"),
        ("aten::_fused_rms_norm_backward", "normalized_shape"),
    }
)


def _encode_tensor(t: torch.Tensor) -> dict:
    return {
        "t": "tensor",
        "shape": list(t.shape),
        "stride": list(t.stride()) if t.layout == torch.strided else [],
        "dtype": str(t.dtype).removeprefix("torch."),
        "device": t.device.type,
    }


def _encode_value(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return _encode_tensor(x)
    if isinstance(x, (list, tuple)):
        return [_encode_value(v) for v in x]
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    return str(x)


def _argument_kinds(func: torch._ops.OpOverload) -> dict[int | str, str]:
    """``size`` or ``scalar`` per argument position and name, for the arguments
    whose values may differ between instances of a region."""
    schema = func._schema
    kinds: dict[int | str, str] = {}
    for i, arg in enumerate(schema.arguments):
        t = arg.real_type
        while isinstance(t, (torch._C.OptionalType, torch._C.ListType)):
            t = t.getElementType()
        if (
            isinstance(t, torch._C.SymIntType)
            or (schema.name, arg.name) in _INT_LIST_SIZE_ARGS
        ):
            kind = "size"
        elif isinstance(t, (torch._C.TensorType, torch._C.NumberType)):
            kind = "scalar"
        else:
            continue
        kinds[arg.name] = kind
        if not arg.kwarg_only:
            kinds[i] = kind
    return kinds


def _annotation(val: Any) -> str:
    if isinstance(val, torch.Tensor):
        shape = ", ".join(map(str, val.shape))
        stride = (
            ", ".join(map(str, val.stride())) if val.layout == torch.strided else ""
        )
        return f"{dtype_abbrs.get(val.dtype, val.dtype)}[{shape}][{stride}]{val.device}"
    return ""


def _code_arg(x: Any) -> str:
    if isinstance(x, dict) and x.keys() == {"node"}:
        return x["node"]
    if isinstance(x, list):
        return "[" + ", ".join(_code_arg(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k!r}: {_code_arg(v)}" for k, v in x.items()) + "}"
    return repr(x)


class _Invocations:
    """Numbers each invocation of a repo function (``sys.monitoring`` PY_START)."""

    def __init__(self) -> None:
        self._calls: dict[int, int] = {}
        self._count = 0

    def __enter__(self) -> "_Invocations":
        mon = sys.monitoring
        mon.use_tool_id(_MONITORING_TOOL_ID, "fusion_finder")
        mon.register_callback(_MONITORING_TOOL_ID, mon.events.PY_START, self._on_start)
        mon.set_events(_MONITORING_TOOL_ID, mon.events.PY_START)
        return self

    def __exit__(self, *exc: Any) -> None:
        mon = sys.monitoring
        mon.set_events(_MONITORING_TOOL_ID, 0)
        mon.register_callback(_MONITORING_TOOL_ID, mon.events.PY_START, None)
        mon.free_tool_id(_MONITORING_TOOL_ID)

    def _on_start(self, code: Any, offset: int) -> Any:
        if not code.co_filename.startswith(_REPO_PREFIXES):
            return sys.monitoring.DISABLE
        self._count += 1
        self._calls[id(sys._getframe(1))] = self._count
        return None

    def call(self, frame: Any) -> int:
        """The invocation number of a live frame. A frame that started before the
        capture gets one when first seen: its address was taken the whole time, so
        no number recorded for another frame can be stale for it."""
        key = id(frame)
        if key not in self._calls:
            self._count += 1
            self._calls[key] = self._count
        return self._calls[key]


class _Modules:
    """The innermost module whose forward is running, per thread."""

    def __init__(self, model_parts: list[torch.nn.Module]) -> None:
        self._fqns: dict[int, str] = {}
        for part in model_parts:
            for name, module in part.named_modules():
                self._fqns.setdefault(id(module), name)
        self._local = threading.local()
        self._handles: list[Any] = []

    def _stack(self) -> list[str]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    def __enter__(self) -> "_Modules":
        def pre(module: torch.nn.Module, args: Any) -> None:
            fqn = self._fqns.get(id(module))
            if fqn is not None:
                self._stack().append(fqn)

        def post(module: torch.nn.Module, args: Any, output: Any) -> None:
            fqn = self._fqns.get(id(module))
            stack = self._stack()
            if fqn is not None and stack and stack[-1] == fqn:
                stack.pop()

        mm = torch.nn.modules.module
        self._handles = [
            mm.register_module_forward_pre_hook(pre),
            mm.register_module_forward_hook(post, always_call=True),
        ]
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self._handles:
            handle.remove()

    def current(self) -> str:
        stack = self._stack()
        return stack[-1] if stack else ""


class _CaptureMode(TorchDispatchMode):
    """Records every ATen op as a node and runs it under its profiler label."""

    supports_higher_order_operators = True

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        # Compiled helpers (FlexAttention, block masks) keep running compiled:
        # otherwise Dynamo skips them under a dispatch mode and they run as eager math.
        return True

    def __init__(self, modules: _Modules, invocations: _Invocations) -> None:
        super().__init__()
        self.records: list[dict] = []
        self._by_name: dict[str, dict] = {}
        self._producer = WeakTensorKeyDictionary()
        self._storage_owner: dict[StorageWeakRef, str] = {}
        self._used: set[str] = set()
        self._counts: Counter[str] = Counter()
        self._seq_node: dict[int, str] = {}
        self._last_seq = torch.autograd._get_sequence_nr()
        self._modules = modules
        self._invocations = invocations
        self._lock = threading.Lock()

    def _new_name(self, base: str) -> str:
        base = "".join(c if c.isalnum() or c == "_" else "_" for c in base) or "op"
        while True:
            n = self._counts[base]
            self._counts[base] += 1
            name = base if n == 0 else f"{base}_{n}"
            if name not in self._used:
                self._used.add(name)
                return name

    def _add(self, record: dict) -> None:
        self.records.append(record)
        self._by_name[record["name"]] = record

    def _storage(self, t: torch.Tensor) -> StorageWeakRef | None:
        try:
            return StorageWeakRef(t.untyped_storage())
        except Exception:
            return None

    def _ref(self, t: torch.Tensor) -> str:
        name = self._producer.get(t)
        if name is not None:
            return name
        name = self._new_name("input")
        storage = self._storage(t)
        owner = self._storage_owner.get(storage) if storage is not None else None
        self._add(
            {
                "name": name,
                "op": "placeholder",
                "target": "",
                "args": [],
                "kwargs": {},
                "match_key": ["", [], {}],
                "val": _encode_tensor(t),
                "phase": "forward",
                "module_fqn": "",
                "src": "",
                "code": "",
                "writes": [],
                "aliases": [owner] if owner else [],
                "before_inductor": True,
                "stack": [],
                "fwd": None,
            }
        )
        self._producer[t] = name
        if storage is not None and owner is None:
            self._storage_owner[storage] = name
        return name

    def _encode(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return {"node": self._ref(x)}
        if isinstance(x, (list, tuple)):
            return [self._encode(v) for v in x]
        if isinstance(x, dict):
            return {str(k): self._encode(v) for k, v in x.items()}
        if isinstance(x, (int, float, bool, str)) or x is None:
            return x
        return str(x)

    def _match_value(self, value: Any, kind: str | None) -> Any:
        if isinstance(value, (list, tuple)):
            return [self._match_value(v, kind) for v in value]
        if isinstance(value, bool):
            return value
        if kind == "size" and isinstance(value, (int, torch.SymInt)):
            return "*"
        if kind == "scalar" and isinstance(value, (int, float, torch.SymInt)):
            return "*"
        if isinstance(value, torch.device):
            return value.type
        return self._encode(value)

    def _storage_effects(
        self, func: Any, args: tuple, kwargs: dict
    ) -> tuple[list[str], list[str]]:
        if not isinstance(func, torch._ops.OpOverload):
            return [], []
        schema = func._schema
        writes, aliased = [], []
        for i, arg in enumerate(schema.arguments):
            if arg.alias_info is None:
                continue
            if not arg.kwarg_only and i < len(args):
                value = args[i]
            elif arg.name in kwargs:
                value = kwargs[arg.name]
            else:
                continue
            leaves = value if isinstance(value, (list, tuple)) else [value]
            names = [self._ref(t) for t in leaves if isinstance(t, torch.Tensor)]
            aliased += names
            if arg.alias_info.is_write:
                writes += names
        if not any(r.alias_info is not None for r in schema.returns):
            aliased = []
        return writes, aliased

    def _frames(self) -> tuple[list[list], bool, str]:
        """The repo frames that issued the op, outermost first; whether a
        checkpoint recompute is on the stack; and, inside backward, what Python
        issued it: "" (autograd's C++ backward formulas), "function" (the
        backward of an ``autograd.Function``), "distributed_function" (that of a
        ``torch.distributed`` one, e.g. FSDP2's post-backward) or "hook" (any
        other Python, e.g. FSDP2's hooks).

        Inside backward only the frames below the autograd engine's entry count:
        the frames above it are the caller of ``backward()``."""
        repo, recompute, below = [], False, []
        frame = sys._getframe(2)
        while frame is not None:
            code = frame.f_code
            filename = code.co_filename
            if code.co_name in _ENGINE_ENTRIES and filename.endswith(
                _AUTOGRAD_GRAPH_FILE
            ):
                break
            if not any(
                code.co_name == name and filename.endswith(suffix)
                for suffix, name in _TRANSPARENT_FRAMES
            ):
                below.append((filename, code.co_name))
            if filename.startswith(_REPO_PREFIXES):
                repo.append(
                    [
                        os.path.relpath(filename, _REPO),
                        frame.f_lineno,
                        code.co_qualname,
                        self._invocations.call(frame),
                    ]
                )
            elif code.co_name == "recompute_fn" and filename.endswith(_CHECKPOINT_FILE):
                recompute = True
            frame = frame.f_back
        if frame is None:
            # Not inside backward() on this thread (forward, or the engine's thread).
            issuer = "hook" if below and torch._C._current_graph_task_id() != -1 else ""
        else:
            issuer = "hook" if below else ""
        if issuer and any(
            name in _FUNCTION_APPLY and filename.endswith(_AUTOGRAD_FUNCTION_FILE)
            for filename, name in below
        ):
            issuer = (
                "distributed_function"
                if not repo and any(_DISTRIBUTED_DIR in f for f, _ in below)
                else "function"
            )
        repo.reverse()
        return repo, recompute, issuer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(func, "namespace", None) == "profiler":
            # record_function's enter/exit ops: no data, no kernels.
            return func(*args, **kwargs)
        with self._lock:
            stack, in_recompute, issuer = self._frames()
            in_backward = torch._C._current_graph_task_id() != -1
            if not in_backward:
                phase = "forward"
            elif in_recompute:
                phase = "recompute"
            else:
                phase = "backward"
            fwd = None
            if phase != "backward":
                issuer = ""
            # Autograd's own backward formulas and an autograd.Function's backward
            # run under the autograd node of the forward op. Hooks and
            # torch.distributed's Functions (FSDP2's post-backward) run under a
            # node that says nothing about them.
            if phase == "backward" and issuer in ("", "function"):
                node = torch._C._current_autograd_node()
                if node is not None:
                    fwd = self._seq_node.get(node._sequence_nr())
            fwd_record = self._by_name.get(fwd) if fwd else None

            if isinstance(func, torch._ops.OpOverload):
                target, base = str(func), func._opname
            else:
                target = getattr(func, "name", lambda: str(func))()
                base = target.rsplit(".", 1)[-1]
            name = self._new_name(base)
            enc_args = self._encode(args)
            enc_kwargs = self._encode(kwargs)
            if isinstance(func, torch._ops.OpOverload):
                kinds = _argument_kinds(func)
                match_key = [
                    target,
                    [self._match_value(v, kinds.get(i)) for i, v in enumerate(args)],
                    {k: self._match_value(v, kinds.get(k)) for k, v in kwargs.items()},
                ]
            else:
                match_key = [target, enc_args, enc_kwargs]
            writes, aliases = self._storage_effects(func, args, kwargs)
            if stack:
                src = f"{stack[-1][0]}:{stack[-1][1]} in {stack[-1][2]}"
            elif fwd_record is not None:
                src = fwd_record["src"]
            else:
                src = ""
            if phase == "backward" and fwd_record is not None:
                module_fqn = fwd_record["module_fqn"]
            else:
                module_fqn = self._modules.current()

        with torch._C._profiler._RecordFunctionFast(f"{name}: {target} ({src})"):
            out = func(*args, **kwargs)

        with self._lock:
            if phase == "forward":
                current = torch.autograd._get_sequence_nr()
                if current != self._last_seq:
                    self._seq_node.setdefault(current - 1, name)
                    self._last_seq = current
            code_args = ", ".join(
                [_code_arg(a) for a in enc_args]
                + [f"{k} = {_code_arg(v)}" for k, v in enc_kwargs.items()]
            )
            annotation = _annotation(out)
            typed = f"{name}: '{annotation}'" if annotation else name
            self._add(
                {
                    "name": name,
                    "op": "call_function",
                    "target": target,
                    "args": enc_args,
                    "kwargs": enc_kwargs,
                    "match_key": match_key,
                    "val": _encode_value(out),
                    "phase": phase,
                    "module_fqn": module_fqn,
                    "src": src,
                    "code": f"{typed} = torch.ops.{target}({code_args})",
                    "writes": writes,
                    "aliases": aliases,
                    "before_inductor": True,
                    "stack": stack,
                    "fwd": fwd,
                    "issuer": issuer,
                }
            )
            if isinstance(out, torch.Tensor):
                self._set_producer(out, name)
            elif isinstance(out, (list, tuple)):
                for i, item in enumerate(out):
                    if not isinstance(item, torch.Tensor):
                        continue
                    item_name = self._new_name("getitem")
                    self._add(
                        {
                            "name": item_name,
                            "op": "call_function",
                            "target": "_operator.getitem",
                            "args": [{"node": name}, i],
                            "kwargs": {},
                            "match_key": ["_operator.getitem", [{"node": name}, i], {}],
                            "val": _encode_tensor(item),
                            "phase": phase,
                            "module_fqn": module_fqn,
                            "src": src,
                            "code": f"{item_name}: '{_annotation(item)}' = {name}[{i}]",
                            "writes": [],
                            "aliases": [name],
                            "before_inductor": True,
                            "stack": stack,
                            "fwd": fwd,
                        }
                    )
                    self._set_producer(item, item_name)
        return out

    def _set_producer(self, t: torch.Tensor, name: str) -> None:
        # An in-place op's output is its input: later readers see the op, as in make_fx.
        self._producer[t] = name
        storage = self._storage(t)
        if storage is not None:
            self._storage_owner.setdefault(storage, name)


class _Capture:
    """The capture of one forward/backward: modules, invocations and ops."""

    def __init__(self, model_parts: list[torch.nn.Module]) -> None:
        self._modules = _Modules(model_parts)
        self._invocations = _Invocations()
        self.mode = _CaptureMode(self._modules, self._invocations)

    def __enter__(self) -> "_Capture":
        self._modules.__enter__()
        self._invocations.__enter__()
        self.mode.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.mode.__exit__(*exc)
        self._invocations.__exit__(*exc)
        self._modules.__exit__(*exc)

    def dump(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(path, "wt") as f:
            for record in self.mode.records:
                f.write(json.dumps(record) + "\n")


def _wrap_forward_backward(trainer: Trainer) -> None:
    """Run the trainer's forward/backward of step 5 under the capture, on the
    launch's first process: rank 0, or with the fake process group the one process
    (``FAKE_PP_RANK`` > 0 makes it a later stage's rank)."""
    engine = trainer.engine
    forward_backward = engine.forward_backward
    path = os.path.join(trainer.config.dump_folder, "graph.jsonl.gz")

    def capture_forward_backward(**kwargs: Any) -> Any:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if engine.num_completed_steps + 1 != _PROFILE_STEP or local_rank != 0:
            return forward_backward(**kwargs)
        with _Capture(engine.model_parts) as capture:
            result = forward_backward(**kwargs)
        capture.dump(path)
        return result

    engine.forward_backward = capture_forward_backward
    step_profiler = engine.step_profiler

    def drain_then_step_profiler() -> None:
        # Without the capture's host overhead the device lags the host; drain it so
        # the previous step's kernels don't run inside the profiled step's window.
        torch.accelerator.synchronize()
        step_profiler()

    engine.step_profiler = drain_then_step_profiler


def _capturing_trainer(owner: type[Trainer]) -> type[Trainer]:
    """A subclass of the recipe's trainer class (``Trainer``, ``FluxTrainer``, ...)
    that captures step 5."""

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(owner.Config):  # pyrefly: ignore [invalid-inheritance]
        pass

    def init(self: Trainer, config: Any) -> None:
        owner.__init__(self, config)
        _wrap_forward_backward(self)

    return type(
        f"FusionFinder{owner.__name__}",
        (owner,),
        {"Config": Config, "__init__": init, "__module__": __name__},
    )


def configure_capture(config: Trainer.Config, out_dir: str) -> Trainer.Config:
    """Profile and capture step 5 of ``config`` into ``out_dir``, all eager.

    The trace goes to ``<out_dir>/profile/iteration_5/rank<rank>_trace.json`` and
    the graph to ``<out_dir>/graph.jsonl.gz``.
    """
    owner = type(config)._owner
    assert owner is not None and issubclass(owner, Trainer), owner
    trainer_cls = _capturing_trainer(owner)
    config = trainer_cls.Config(
        **{
            f.name: getattr(config, f.name)
            for f in dataclasses.fields(config)
            if f.init
        }
    )
    config.dump_folder = os.path.abspath(out_dir)
    # Accelerator graph replay would hide the per-op labels.
    config.training.disable_accelerator_graphs = True
    config.training.steps = _PROFILE_STEP
    config.profiler.trace = KinetoTraceProfiler.Config(
        freq=_PROFILE_STEP, save_folder="profile"
    )
    # All glue runs eagerly, including the glue of today's local_compile regions;
    # note which ones the recipe compiles.
    os.makedirs(config.dump_folder, exist_ok=True)
    with open(os.path.join(config.dump_folder, "recipe_local_compile.json"), "w") as f:
        json.dump({"regions": list(config.model.local_compile.regions)}, f)
    config.model.local_compile.regions = []
    config.checkpointer = None
    config.validator = None
    config.debug.seed = 42
    return config
