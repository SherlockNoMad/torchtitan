# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V3 multi-head latent attention."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.common.attention import (
    Attention,
    FlexAttentionMetadata,
    MLAAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import (
    _complex_cache_rows,
    _complex_rope_region,
    _RotatePairs,
    ComplexRoPE,
    RoPE,
)

__all__ = ["DeepSeekMLAAttention"]


class DeepSeekMLAAttention(Attention):
    """DeepSeek V3 multi-head latent attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        dim: int
        wq: Linear.Config | None = None
        wq_a: Linear.Config | None = None
        wq_b: Linear.Config | None = None
        wkv_a: Linear.Config
        wo: Linear.Config
        q_lora_rank: int = 0
        kv_lora_rank: int = 512
        q_norm: RMSNorm.Config
        kv_norm: RMSNorm.Config
        qk_nope_head_dim: int = 128
        qk_rope_head_dim: int = 64
        v_head_dim: int = 128
        rope: RoPE.Config
        inner_attention: MLAAttention.Config  # pyrefly: ignore[bad-override]
        mscale: float = 1.0

        @property
        def softmax_scale(self) -> float:
            qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
            scale = qk_head_dim**-0.5
            mscale = self.rope.attention_factor(mscale=self.mscale)
            return scale * mscale * mscale

        def __post_init__(self) -> None:
            Attention.Config.__post_init__(self)
            if not isinstance(self.inner_attention, MLAAttention.Config):
                raise ValueError(
                    "DeepSeekMLAAttention requires an MLAAttention.Config, "
                    f"but got {type(self.inner_attention).__qualname__}."
                )

        def flops(self, positions: torch.Tensor) -> int:
            from torchtitan.models.common.flops import quadratic_attention_flops

            # A causal query at document position p attends to p + 1 keys.
            return quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                num_keys=positions + 1,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim

        if self.q_lora_rank == 0:
            assert config.wq is not None, "wq is required when q_lora_rank == 0"
            self.wq = config.wq.build()
        else:
            assert (
                config.wq_a is not None and config.wq_b is not None
            ), "wq_a and wq_b are required when q_lora_rank > 0"
            self.wq_a = config.wq_a.build()
            self.q_norm = config.q_norm.build()
            self.wq_b = config.wq_b.build()

        # TODO(fegin): revisit
        # https://github.com/pytorch/torchtitan/pull/2785#discussion_r3034078575
        self.wkv_a = config.wkv_a.build()
        self.kv_norm = config.kv_norm.build()
        self.inner_attention = config.inner_attention.build()
        self.wo = config.wo.build()
        self.softmax_scale = config.softmax_scale

        self.rope = config.rope.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata,
        positions: torch.Tensor | None = None,
    ):
        # The MLA projection branches all consume x. Gather once here.
        x = maybe_gather_tp_input(self, x)

        num_tokens = x.shape[0]

        # Query projection
        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_a(x)
            # q_norm reads the wq_a projection output with bare ops.
            remat.recompute_needs_tensor(q)
            q = self.wq_b(self.q_norm(q))

        # TODO(pianpwk): same QKV:S(1) unflatten case handled by even sharding
        with spmd.local():
            q = q.view(num_tokens, -1, self.qk_head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    q,
                    spmd.V,
                    spmd.PartitionSpec(("dp", "cp"), "tp", None),
                )

        # Key-value projection
        kv = self.wkv_a(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

        # rope, the query concat, and kv_norm read the query and wkv_a projection
        # outputs with bare ops.
        remat.recompute_needs_tensor(q, kv, k_pe)
        q, k_pe = self._apply_rope_to_q_and_k_pe(q, k_pe, positions)

        kv_c_normed = self.kv_norm(kv)

        with spmd.local():
            k_shared_TR = k_pe.squeeze(1)

        output = self.inner_attention(
            q,
            kv_c_normed,
            k_shared_TR,
            attention_metadata=attention_metadata,
            scale=self.softmax_scale,
        )
        # The copy below reads the MLA attention output with bare ops.
        remat.recompute_needs_tensor(output)
        output = output.contiguous().view(num_tokens, -1)
        return self.wo(output)

    def _apply_rope_to_q_and_k_pe(
        self,
        q: torch.Tensor,
        k_pe: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate the rope dims of ``q`` and ``k_pe``.

        Args:
            q: ``[T, H, qk_nope_head_dim + qk_rope_head_dim]`` query.
            k_pe: ``[T, qk_rope_head_dim]`` key rope dims, shared by all heads.
            positions: ``[T]`` position ids, or ``None`` for ``0..T-1``.

        Returns:
            The rotated query, same shape as ``q``, and the rotated ``k_pe`` as
            ``[T, 1, qk_rope_head_dim]``.
        """
        if type(self.rope) is ComplexRoPE:
            return _mla_qk(q, k_pe, positions, self.rope.cache)
        # ComplexRoPE subclasses, which may replace forward, and other RoPEs.
        return self._split_rope_cat(q, k_pe, positions)

    # Cat options: as _mla_qk's.
    @local_compile(
        "mla_qk",
        is_batch_invariant=True,
        is_bitwise=False,
        options={
            "max_pointwise_cat_inputs": 0,
            "max_complex_pointwise_cat_inputs": 0,
            "triton.autotune_pointwise": False,
        },
    )
    def _split_rope_cat(
        self,
        q: torch.Tensor,
        k_pe: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_apply_rope_to_q_and_k_pe`` with any RoPE: split -> rope -> cat."""
        k_pe = k_pe.unsqueeze(1)
        q_nope, q_pe = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        # Traced in this region, the RoPE modules' forwards run their rope region, never a
        # kernel override.
        q_pe, k_pe = self.rope(q_pe, k_pe, positions)
        return torch.cat([q_nope, q_pe], dim=-1), k_pe


# Cat options: _RotateTail concatenates q's untouched int32 words with the rotated ones;
# Inductor's default pointwise cat makes that masked loads, slower than a plain cat.
# No pointwise autotuning, as in ComplexRoPE.forward: RoPE is inlined here, so this region's options apply.
@kernel_override("mla_qk")
@local_compile(
    "mla_qk",
    is_batch_invariant=True,
    is_bitwise=False,
    options={
        "max_pointwise_cat_inputs": 0,
        "max_complex_pointwise_cat_inputs": 0,
        "triton.autotune_pointwise": False,
    },
)
def _mla_qk(
    q: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor | None,
    cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the rope dims of ``q`` and ``k_pe`` with ``ComplexRoPE``.

    ``DeepSeekMLAAttention._apply_rope_to_q_and_k_pe`` for a ``ComplexRoPE``,
    with its ``cache`` buffer passed in.

    Kernel contract (``mla_qk``), with ``N`` the nope and ``R`` the rope
    columns per head (``R = k_pe.shape[-1]``, ``N = q.shape[-1] - R``):

    - ``q``: ``[T, H, N + R]`` (bf16 in training), rank-local heads, nope
      columns then rope columns. ``k_pe``: ``[T, R]`` in the same dtype, the
      rope key shared by all heads (a strided view of the ``wkv_a`` output).
    - ``positions``: int64 ``[T]``, or ``None`` for ``0 .. T-1``.
    - ``cache``: complex64 ``[max_context_length, R / 2]``,
      ``exp(i * position * inv_freq)``; it does not require grad.
    - The rope columns of each head of ``q`` and of ``k_pe`` are rotated as
      ``complex_rope`` (``common/rope.py``) does; the nope columns are copied.
      Compiled, a contiguous bf16 ``q`` rotates in place in its row viewed as
      int32 pairs, with the same float32 arithmetic.
    - Returns ``q`` ``[T, H, N + R]`` and ``k_pe`` ``[T, 1, R]``, contiguous,
      in the input dtypes.
    - Backward: copied columns pass the output gradient through; rotated
      columns rotate it by the opposite angle in float32, cast once to the
      input dtype. ``cache`` and ``positions`` get no gradient.
    - Not covered: RoPEs other than exactly ``ComplexRoPE`` run
      ``DeepSeekMLAAttention._split_rope_cat``.
    """
    k_pe = k_pe.unsqueeze(1)
    if (
        torch.compiler.is_compiling()
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
    ):
        # Under compile, ComplexRoPE's cache holds adjacent (cos, sin) pairs, so a contiguous
        # bf16 q can rotate inside its row viewed as int32 pairs (_RotateTail). Eager keeps
        # split -> rope -> cat below.
        cos_sin = _complex_cache_rows(cache, q, positions).unflatten(-1, (-1, 2))
        cos, sin = cos_sin[..., 0], cos_sin[..., 1]
        return _RotateTail.apply(q, cos, sin), _RotatePairs.apply(k_pe, cos, sin)
    rope_head_dim = k_pe.shape[-1]
    q_nope, q_pe = torch.split(q, [q.shape[-1] - rope_head_dim, rope_head_dim], dim=-1)
    # The rope region without the complex_rope override, which mla_qk's covers.
    q_pe, k_pe = _complex_rope_region(q_pe, k_pe, positions, cache)
    return torch.cat([q_nope, q_pe], dim=-1), k_pe


class _RotateTail(torch.autograd.Function):
    """Rotate the last ``2 * cos.shape[-1]`` dims of contiguous bf16 rows; copy the rest.

    The rotation runs on the whole row viewed as int32 pairs: slicing the tail out first gives
    a strided view, which ``_RotatePairs`` can only read as halves. A Function because the int32
    views have no autograd. Needs an even storage offset; q comes straight from its projection.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(cos, sin)
        return _RotateTail.rotate(x, cos, sin)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # pyrefly: ignore[bad-override]
        cos, sin = ctx.saved_tensors
        return _RotateTail.rotate(grad, cos, -sin), None, None

    @staticmethod
    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        words = x.view(torch.int32)
        num_pairs = cos.shape[-1]
        kept, tail = words.split([words.shape[-1] - num_pairs, num_pairs], dim=-1)
        rotated = _RotatePairs.rotate(tail, cos, sin)
        return torch.cat([kept, rotated], dim=-1).view(torch.bfloat16)
