# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from torchtitan.config.function import Function
from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.distributed.local_compile import local_compile


class BinaryActivationFn(Function[torch.Tensor], ABC):
    """Base class for gated activations such as SwiGLU, applied to ``w13``'s output.

    Each subclass's ``__call__`` passes ``gate_up [..., 2, F]`` to its module-level
    activation function (``_swiglu`` for ``SwiGLU``), which unbinds it and applies
    the activation, all inside the ``fused_binary_activation`` region. That function
    is also the activation's ``@kernel_override`` point.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Function.Config):
        pass

    @abstractmethod
    def __call__(
        self, gate_up: torch.Tensor, *, offsets: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply the activation to ``gate_up``: ``[..., 0, :]`` is gate, ``[..., 1, :]`` is up.

        Args:
            gate_up: ``[..., 2, F]``, as ``w13`` returns it.
            offsets: for routed experts, where each expert's rows end. Rows past
                ``offsets[-1]`` are padding that a kernel may skip (FusedSwiGLU does).
                The compiled path computes every row and never reads ``offsets``.

        Example:

            hidden_TF = activation_fn(w13(x_TD))  # w13 returns [T, 2, F]
        """


# The fused_binary_activation region, on each BinaryActivationFn subclass's activation
# function below. Each must compile with fullgraph=True and stay elementwise: the region
# is marked batch invariant.
# recompile_limit=16: ~3 graphs per static F; DeepSeek-V3 at TP8 needs 10 (default 8).
# Backward stacks the gate and up gradients into [..., 2, F]. Both limits at 0 make Inductor write
# each gradient into its half, not one kernel that picks a half per element. Both are needed.
# autotune_pointwise=False keeps Inductor's default vectorized 1D block config instead of letting
# small-T warmup pick the half-block config (1.3-1.8x slower at large T), and keeps block choices
# deterministic across runs.
_fused_binary_activation = local_compile(
    "fused_binary_activation",
    is_batch_invariant=True,
    is_bitwise=False,
    recompile_limit=16,
    options={
        "max_pointwise_cat_inputs": 0,
        "max_complex_pointwise_cat_inputs": 0,
        "triton.autotune_pointwise": False,
    },
)


def _unbind_gate_up(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``gate_up [..., 2, F]`` into gate and up, each ``[..., F]``.

    Each activation function calls it first, inside the compiled region, so backward
    writes one ``[..., 2, F]`` gradient instead of autograd copying two gradients into
    it.
    """
    # Keep F static. Without this, the second F this region sees (e.g. dense FFN,
    # then experts) makes Dynamo recompile it for any F, and that kernel divides by
    # a runtime F: ~1.9x slower fwd+bwd, ~1.25x slower no-grad forward.
    torch._dynamo.mark_static(gate_up, -1)
    gate, up = gate_up.unbind(-2)
    return gate, up


class UnaryActivationFn(Function[torch.Tensor], ABC):
    """Base class for configurable one-input activation functions."""

    @dataclass(kw_only=True, slots=True)
    class Config(Function.Config):
        pass

    @abstractmethod
    def __call__(
        self,
        x: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        pass


class Sigmoid(UnaryActivationFn):
    """Sigmoid activation."""

    @dataclass(kw_only=True, slots=True)
    class Config(UnaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def __call__(
        self,
        x: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        return torch.sigmoid(x)


class SiLU(UnaryActivationFn):
    """SiLU activation."""

    @dataclass(kw_only=True, slots=True)
    class Config(UnaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def __call__(
        self,
        x: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        return F.silu(x)


class Softmax(UnaryActivationFn):
    """Softmax activation."""

    @dataclass(kw_only=True, slots=True)
    class Config(UnaryActivationFn.Config):
        dim: int = -1

    def __init__(self, config: Config) -> None:
        self.dim = config.dim

    def __call__(
        self,
        x: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        return F.softmax(x, dim=self.dim)


class SqrtSoftplus(UnaryActivationFn):
    """Square root of softplus activation."""

    @dataclass(kw_only=True, slots=True)
    class Config(UnaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def __call__(
        self,
        x: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        return F.softplus(x).sqrt()


@kernel_override("swiglu")
@_fused_binary_activation
def _swiglu(
    gate_up_T2F: torch.Tensor, *, offsets: torch.Tensor | None = None
) -> torch.Tensor:
    """SwiGLU of ``w13``'s output: ``silu(gate) * up``.

    Kernel contract:

    - Inputs: ``gate_up_T2F`` ``[T, 2, F]`` (``[..., 2, F]`` if the tokens keep a
      batch dim), ``w13``'s output: ``[..., 0, :]`` is the gate, ``[..., 1, :]`` the
      up projection; bf16 in mixed-precision training. ``offsets``, for routed
      experts, int32 ``[E]`` where each expert's rows end: rows past
      ``offsets[-1]`` are padding a kernel may skip. This reference computes every
      row and never reads ``offsets``.
    - Output: ``[..., F]`` in ``gate_up_T2F``'s dtype, ``silu(gate) * up``; ``silu``
      and the product each round to that dtype.
    - Backward: the gradient of ``gate_up_T2F``, ``[..., 2, F]`` in its dtype, gate
      gradient ``silu'(gate) * (g * up)`` and up gradient ``g * silu(gate)`` for
      the output gradient ``g``. The reference runs autograd's ops, each rounding
      to the dtype.
    """
    gate, up = _unbind_gate_up(gate_up_T2F)
    return F.silu(gate) * up


class SwiGLU(BinaryActivationFn):
    """SwiGLU activation."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def __call__(
        self, gate_up: torch.Tensor, *, offsets: torch.Tensor | None = None
    ) -> torch.Tensor:
        return _swiglu(gate_up, offsets=offsets)


@kernel_override("limited_swiglu")
@_fused_binary_activation
def _limited_swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    limit: float,
) -> torch.Tensor:
    """SwiGLU of ``w13``'s output with clamped inputs: ``silu(g) * u``.

    Here ``g = gate.clamp(max=limit)`` and ``u = up.clamp(-limit, limit)``.

    Kernel contract:

    - Inputs: ``gate_up_T2F`` and ``offsets`` as for ``_swiglu``; ``limit``, a
      positive float (DeepSeek-V4's ``swiglu_limit``, 10.0).
    - Output: ``[..., F]`` in ``gate_up_T2F``'s dtype, ``silu(g) * u``; ``silu`` and
      the product each round to that dtype.
    - Backward: the gradient of ``gate_up_T2F``, ``[..., 2, F]`` in its dtype, as
      for ``_swiglu`` with ``g`` and ``u``, and zero where a clamp is active
      (``gate > limit``, ``|up| > limit``). The reference runs autograd's ops,
      each rounding to the dtype.
    """
    gate, up = _unbind_gate_up(gate_up_T2F)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


class LimitedSwiGLU(BinaryActivationFn):
    """SwiGLU that clamps gate above and up on both sides (DeepSeek-V4 ``swiglu_limit``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        limit: float

        def __post_init__(self) -> None:
            if not math.isfinite(self.limit) or self.limit <= 0:
                raise ValueError(f"limit must be finite and positive, got {self.limit}")

    def __init__(self, config: Config) -> None:
        self.limit = config.limit

    def __call__(
        self, gate_up: torch.Tensor, *, offsets: torch.Tensor | None = None
    ) -> torch.Tensor:
        return _limited_swiglu(gate_up, offsets=offsets, limit=self.limit)


@kernel_override("clamped_swiglu")
@_fused_binary_activation
def _clamped_swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    """gpt-oss's clamped SwiGLU of ``w13``'s output: ``s + s * u``.

    Here ``s = g * sigmoid(alpha * g)``, ``g = gate.clamp(max=limit)`` and
    ``u = up.clamp(-limit, limit)``.

    Kernel contract:

    - Inputs: ``gate_up_T2F`` and ``offsets`` as for ``_swiglu``; ``alpha`` and
      ``limit``, positive floats (1.702 and 7.0 in every gpt-oss flavor).
    - Output: ``[..., F]`` in ``gate_up_T2F``'s dtype. ``alpha * g``, the sigmoid
      and ``s`` each round to that dtype; ``addcmul(s, s, u)`` rounds once.
    - Backward: the gradient of ``gate_up_T2F``, ``[..., 2, F]`` in its dtype,
      zero where a clamp is active (``gate > limit``, ``|up| > limit``). The
      reference runs autograd's ops, each rounding to the dtype.
    """
    gate, up = _unbind_gate_up(gate_up_T2F)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    silu = gate * torch.sigmoid(alpha * gate)
    return torch.addcmul(silu, silu, up)


class ClampedSwiGLU(BinaryActivationFn):
    """Clamped SwiGLU with configurable sigmoid scale and input bound."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        alpha: float = 1.702
        limit: float = 7.0

        def __post_init__(self) -> None:
            if not math.isfinite(self.alpha) or self.alpha <= 0:
                raise ValueError(f"alpha must be finite and positive, got {self.alpha}")
            if not math.isfinite(self.limit) or self.limit <= 0:
                raise ValueError(f"limit must be finite and positive, got {self.limit}")

    def __init__(self, config: Config) -> None:
        self.alpha = config.alpha
        self.limit = config.limit

    def __call__(
        self, gate_up: torch.Tensor, *, offsets: torch.Tensor | None = None
    ) -> torch.Tensor:
        return _clamped_swiglu(
            gate_up, offsets=offsets, alpha=self.alpha, limit=self.limit
        )


@kernel_override("situ_glu")
@_fused_binary_activation
def _situ_glu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    beta: float,
    linear_beta: float | None,
) -> torch.Tensor:
    """Kimi's SiTU-GLU of ``w13``'s output, evaluated in fp32.

    With ``g = gate.float()`` and ``u = up.float()``:
    ``beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)``,
    or ``... * u`` if ``linear_beta`` is None.

    Kernel contract:

    - Inputs: ``gate_up_T2F`` and ``offsets`` as for ``_swiglu``; ``beta``, a float,
      and ``linear_beta``, a float or None (4.0 and 25.0 in Kimi K3 and Inkling 2).
    - Output: ``[..., F]`` in ``gate_up_T2F``'s dtype: every op in fp32, the
      product rounded once to that dtype.
    - Backward: the gradient of ``gate_up_T2F``, ``[..., 2, F]`` in its dtype:
      autograd's ops in fp32, each half rounded once to the dtype.
    """
    gate, up = _unbind_gate_up(gate_up_T2F)
    input_dtype = gate.dtype
    gate = gate.float()
    up = up.float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(input_dtype)


# TODO: move to models/kimi_k3, its only user.
class SiTUGLU(BinaryActivationFn):
    """Kimi's SiTU-GLU activation, evaluated in FP32."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        beta: float = 1.0
        linear_beta: float | None = None

    def __init__(self, config: Config) -> None:
        self.beta = config.beta
        self.linear_beta = config.linear_beta

    def __call__(
        self, gate_up: torch.Tensor, *, offsets: torch.Tensor | None = None
    ) -> torch.Tensor:
        return _situ_glu(
            gate_up, offsets=offsets, beta=self.beta, linear_beta=self.linear_beta
        )
