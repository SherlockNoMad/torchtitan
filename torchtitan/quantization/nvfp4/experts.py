# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 grouped-linear building blocks."""

# Shape suffix legend: R = routed tokens, E = experts, I = input features,
# O = combined output features.

from dataclasses import dataclass
from typing import cast

import torch
from torchao.prototype.moe_training.nvfp4_training.nvfp4_grouped_mm import (
    _to_nvfp4_rht_rs_then_scaled_grouped_mm,
)

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.models.base.module import Module

from .linear import _HARDCODED_SIGN_VECTOR


_nvfp4_grouped_linear_cache: dict[type, type] = {}


@kernel_override("nvfp4_grouped_mm")
def _nvfp4_grouped_mm(
    input_RI: torch.Tensor,
    weight_EOI: torch.Tensor,
    offsets_E: torch.Tensor,
    *,
    rht_sign_vector: tuple[int, ...],
    sr_seed: torch.Tensor,
) -> torch.Tensor:
    """NVFP4 grouped matmul ``input_RI @ weight_EOI[e].T`` per expert, with autograd.

    Everything ``NVFP4GroupedLinear`` runs per call: the dynamic NVFP4 casts of
    the input, the expert weights and (in backward) the output gradient, and
    the three grouped GEMMs (FPROP, DGRAD, WGRAD). A kernel replacing this
    function returns the same output and, through its own autograd, the same
    gradients for ``input_RI`` and ``weight_EOI``, bit for bit; the reference
    is TorchAO's ``_to_nvfp4_rht_rs_then_scaled_grouped_mm`` with
    ``pad_token_groups_for_grouped_mm=False`` and its defaults
    (``KernelPreference.AUTO``, ``use_fast_math=True``), which matches
    TransformerEngine's NVFP4 recipe under ``NVTE_USE_FAST_MATH=1``.

    Args:
        input_RI: ``[R, I]`` BF16 routed rows grouped by expert. ``I`` is a
            multiple of 128.
        weight_EOI: ``[E, O, I]`` BF16 expert weights. ``O`` is a multiple of
            128.
        offsets_E: ``[E]`` int32 cumulative row ends. Every group is a
            multiple of 128 rows (the token dispatcher pads them); rows from
            ``offsets_E[-1]`` on are spare capacity, never read.
        rht_sign_vector: The 16 signs of the Random Hadamard Transform; the
            RHT matrix is ``diag(rht_sign_vector) @ H_16`` (normalized
            16-point Hadamard), in BF16.
        sr_seed: ``[1]`` int64 CUDA seed of the stochastic rounding.

    Returns:
        ``[R, O]`` BF16. Rows from ``offsets_E[-1]`` on carry no contract, and
        neither do those of the input gradient.

    Casts (NVFP4: E2M1 values, one E4M3 scale per 16 values along the GEMM's
    contraction dim, and an FP32 tensorwise scale ``amax / (448 * 6)`` per
    expert group). With ``S = (448 * 6) / amax`` in FP32 (correctly rounded;
    1 when ``amax`` is 0), a block (16 values; 16 x 16 for the weight) with
    largest magnitude ``vmax`` gets the scale ``e4m3(min(vmax * (S / 6), 448))``.
    Each value is multiplied by the reciprocal of ``scale * (1 / S)``
    (approximate for the input and the output gradient, correctly rounded for
    the weight), clamped to +-6 and cast to E2M1: round to nearest even
    (``cvt.rn.satfinite.e2m1x2.f32``) or, where stated, stochastically
    (``cvt.rs.satfinite.e2m1x4.f32``).

    - FPROP: the input rowwise, without RHT, ``amax`` per group; the weight in
      16 x 16 blocks, ``amax`` per expert (one cast serves FPROP and DGRAD).
    - WGRAD input operand: the 16-point RHT of each group's columns (along
      ``R``), then the cast with the post-RHT ``amax`` per group.
    - Output gradient: rowwise for DGRAD, RHT columnwise for WGRAD, both with
      stochastic rounding from a Philox state
      ``[sr_seed, col_offset, sr_seed ^ 1, row_offset]``, where ``col_offset``
      and ``row_offset`` are two ``torch.randint(0, 2**32)`` draws, in that
      order, from the default CUDA generator in backward.

    WGRAD of an expert that received no rows is zero.
    """
    return _to_nvfp4_rht_rs_then_scaled_grouped_mm(
        input_RI,
        weight_EOI,
        rht_sign_vector,
        sr_seed,
        offs=offsets_E,
        pad_token_groups_for_grouped_mm=False,
    )


def _get_nvfp4_grouped_linear_cls(parent_cls: type) -> type:
    """Get or create an NVFP4-quantized subclass of a GroupedLinear class."""
    if parent_cls in _nvfp4_grouped_linear_cache:
        return _nvfp4_grouped_linear_cache[parent_cls]

    parent_config_cls = parent_cls.Config  # type: ignore[attr-defined]

    class NVFP4GroupedLinear(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[misc]
            pass

        def __init__(self, config: Config):
            super().__init__(config)
            module = cast(Module, self)
            module.register_buffer("_sr_seed", None, persistent=False)
            module.register_buffer("_rht_sign_vector", None, persistent=False)
            self._rht_sign_vector_tuple = None

        def _refresh_rht_sign_vector_tuple(self) -> None:
            sign_vector = self._rht_sign_vector
            if sign_vector is not None and sign_vector.device.type != "meta":
                sign_vector = sign_vector.reshape(-1)
            self._rht_sign_vector_tuple = (
                None
                if sign_vector is None or sign_vector.device.type == "meta"
                else tuple(int(value) for value in sign_vector.tolist())
            )

        def _load_from_state_dict(self, *args, **kwargs):
            super()._load_from_state_dict(*args, **kwargs)
            self._refresh_rht_sign_vector_tuple()

        @property
        def rht_sign_vector(self) -> tuple[int, ...]:
            if self._rht_sign_vector_tuple is None:
                self._refresh_rht_sign_vector_tuple()
            if self._rht_sign_vector_tuple is None:
                raise RuntimeError("rht_sign_vector is not materialized")
            return self._rht_sign_vector_tuple

        def _init_self_buffers(
            self, *, buffer_device: torch.device | None = None
        ) -> None:
            super()._init_self_buffers(buffer_device=buffer_device)
            dev = (
                buffer_device
                if buffer_device is not None
                else next(cast(Module, self).parameters()).device
            )
            self._sr_seed = torch.randint(
                -9_223_372_036_854_775_808,
                9_223_372_036_854_775_807,
                (1,),
                dtype=torch.int64,
                device=dev,
            )
            self._rht_sign_vector = torch.tensor(
                _HARDCODED_SIGN_VECTOR, dtype=torch.int8, device=dev
            )
            self._refresh_rht_sign_vector_tuple()

        def _grouped_mm(self, *, input_RI, weight_EOI, offsets_E):
            return _nvfp4_grouped_mm(
                input_RI,
                weight_EOI,
                offsets_E,
                rht_sign_vector=self.rht_sign_vector,
                sr_seed=self._sr_seed,
            )

    NVFP4GroupedLinear.__name__ = f"NVFP4{parent_cls.__name__}"
    NVFP4GroupedLinear.__qualname__ = f"NVFP4{parent_cls.__name__}"
    _nvfp4_grouped_linear_cache[parent_cls] = NVFP4GroupedLinear
    return NVFP4GroupedLinear
