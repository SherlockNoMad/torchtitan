# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in kernel replacements for declared functions.

torchtitan declares a function that an external kernel may replace with
``@kernel_override("name")``. A user opts in by mapping the name to a kernel,
in config with ``--override name:module.kernel`` (stored in
``OverrideConfig.kernels``), or in code with the ``override_kernels`` context
manager::

    @staticmethod
    @kernel_override("qwen3_5_attn_output_gate")
    def _apply_output_gate(out_THV, gate_THV): ...

    with override_kernels({"qwen3_5_attn_output_gate": "my_kernels.attn_output_gate"}):
        loss = model(tokens)  # the gate runs the kernel, forward and backward

Inside the block, each call to a declared function runs its kernel with the
same arguments. Outside it, the function runs unchanged. See the "Kernel
overrides" section of ``torchtitan/config/OVERRIDE.md``.

Profilers see each call, kernel or not, tagged ``ko::<name>``, so a trace
attributes device time to declared functions:

- while the torch profiler records: the call runs in a ``ko::<name>`` range
  (``ko::<name>:rc`` when it runs inside backward, i.e. activation
  recompute), and the backward of each autograd node it created in a
  ``ko::<name>:bwd`` range;
- while an accelerator graph captures with annotations: its kernels carry
  ``{"name": "ko::<name>"}`` (``"phase": "rc"`` inside backward), and its
  nodes' backward kernels the same plus ``"autograd_phase": "backward"``
  (``accelerator_graph.annotate_kernels``).

Otherwise, and in code torch.compile traces, a call does no tagging work.
"""

import contextlib
import functools
import importlib
import logging
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar

import torch

# TODO: torch has no public query for "the profiler is recording";
# torch.autograd.profiler._is_profiler_enabled is the flag torch.profiler sets.
from torch.autograd import profiler as _autograd_profiler

from torchtitan.distributed import accelerator_graph

logger = logging.getLogger(__name__)

_graphs = accelerator_graph.accelerator_graph_manager
# Bound once: a module global is two attribute lookups cheaper per call.
_is_compiling = torch.compiler.is_compiling

_F = TypeVar("_F", bound=Callable[..., Any])

_DECLARED: dict[str, Callable[..., Any]] = {}
# Process-global rather than thread-local: activation recompute replays the
# forward on autograd's backward thread, and must run the same kernels as the
# original forward.
_ACTIVE: dict[str, Callable[..., Any]] = {}


def _qualname(fn: Callable[..., Any]) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def _bracket_backward(label: str, node: torch.autograd.graph.Node) -> None:
    """Run ``node``'s backward inside a ``label`` profiler range. A leaf's
    AccumulateGrad node is skipped: it is created once and cached, so its
    first user would own every later accumulation."""
    if node.name() == "torch::autograd::AccumulateGrad":
        return
    ranges: list[Any] = []

    def pre(grad_outputs: Any) -> None:
        ranges.append(torch.profiler.record_function(label))
        ranges[-1].__enter__()

    def post(grad_inputs: Any, grad_outputs: Any) -> None:
        if ranges:
            ranges.pop().__exit__(None, None, None)

    node.register_prehook(pre)
    node.register_hook(post)


@contextlib.contextmanager
def _profiling_tags(name: str) -> Iterator[None]:
    """Tag one call of declared function ``name`` (module docstring)."""
    tag = f"ko::{name}"
    # TODO: torch has no public "inside backward" query; torch.utils.checkpoint
    # uses this private one. Inside backward, the call is activation recompute.
    recompute = torch._C._current_graph_task_id() != -1
    with contextlib.ExitStack() as stack:
        if _autograd_profiler._is_profiler_enabled:
            stack.enter_context(
                torch.profiler.record_function(tag + (":rc" if recompute else ""))
            )
            stack.enter_context(
                torch.autograd.graph.node_creation_hook(
                    functools.partial(_bracket_backward, tag + ":bwd")
                )
            )
        stack.enter_context(
            accelerator_graph.annotate_kernels(
                {"name": tag, "phase": "rc"} if recompute else {"name": tag}
            )
        )
        yield


def kernel_override(name: str) -> Callable[[_F], _F]:
    """Declare ``name`` as a point where an opt-in kernel replaces this function.

    The kernel receives the function's arguments unchanged (``self`` included
    for methods) and returns the same outputs. Place this decorator above
    ``@local_compile`` so an active kernel replaces the compiled region too.

    Args:
        name: Name users map to a kernel, unique across torchtitan.
    """

    def decorate(reference: _F) -> _F:
        if name in _DECLARED:
            raise ValueError(
                f"Kernel override {name!r} is already declared by "
                f"{_qualname(_DECLARED[name])}."
            )
        _DECLARED[name] = reference

        @functools.wraps(reference)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kernel = _ACTIVE.get(name)
            fn = reference if kernel is None else kernel
            # is_compiling() first: torch.compile then never reads (and guards
            # on) the two flags, so starting the profiler or a capture doesn't
            # recompile the enclosing region.
            if _is_compiling() or not (
                _autograd_profiler._is_profiler_enabled or _graphs.annotating
            ):
                return fn(*args, **kwargs)
            with _profiling_tags(name):
                return fn(*args, **kwargs)

        return wrapped  # pyrefly: ignore [bad-return]

    return decorate


def _import_kernel(target: str) -> Callable[..., Any]:
    module_name, sep, attr = target.rpartition(".")
    if not sep or not module_name or not attr:
        raise ValueError(f"Kernel {target!r} must be a 'module.attribute' import path.")
    kernel = getattr(importlib.import_module(module_name), attr, None)
    if not callable(kernel):
        raise ValueError(f"Kernel {target!r} is not a callable in {module_name}.")
    return kernel


def resolve_kernels(
    kernels: Mapping[str, str | Callable[..., Any]],
) -> dict[str, Callable[..., Any]]:
    """Import kernels given as ``module.attribute`` paths and check their names.

    Raises:
        ValueError: A path that names no callable, or a name that no
            ``@kernel_override`` declares.
    """
    resolved = {
        name: _import_kernel(kernel) if isinstance(kernel, str) else kernel
        for name, kernel in kernels.items()
    }
    # Checked after importing kernels: a kernel module may import the
    # torchtitan module that declares its name.
    undeclared = sorted(set(resolved) - set(_DECLARED))
    if undeclared:
        raise ValueError(
            f"Kernel overrides {undeclared} are not declared by any "
            f"@kernel_override; declared names are {sorted(_DECLARED)}."
        )
    return resolved


@contextlib.contextmanager
def override_kernels(
    kernels: Mapping[str, str | Callable[..., Any]],
) -> Iterator[None]:
    """Run declared functions as the given kernels inside the block.

    Args:
        kernels: Declared name -> kernel, as a callable or as the
            ``module.attribute`` path ``OverrideConfig.kernels`` holds. Paths
            are imported on entry. An inner block overrides an outer one for
            the names it lists.

    Raises:
        ValueError: As ``resolve_kernels``.
    """
    resolved = resolve_kernels(kernels)
    previous = {name: _ACTIVE.get(name) for name in resolved}
    _ACTIVE.update(resolved)
    for name, kernel in resolved.items():
        logger.info("[Kernel override] %s -> %s", name, _qualname(kernel))
    try:
        yield
    finally:
        for name, kernel in previous.items():
            if kernel is None:
                del _ACTIVE[name]
            else:
                _ACTIVE[name] = kernel


__all__ = ["kernel_override", "override_kernels", "resolve_kernels"]
