# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# imported from black-forest-labs/FLUX
# Shape suffixes: B = batch, L = per-sample sequence, T = packed tokens,
# D = feature dimension, H = heads, K = query/key head dimension, V = value dimension,
# F = MLP hidden dimension.
import math
from dataclasses import dataclass, field

import spmd_types as spmd
import torch
from einops import rearrange
from torch import nn, Tensor

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module, Sequential

from torchtitan.models.common.activation import SiLU
from torchtitan.models.common.attention import (
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import GELU, RMSNorm

DP = MeshAxisName.DP
CP = MeshAxisName.CP

# eps of the parameter-free LayerNorm in every adaLN modulation, as in FLUX.
_ADALN_NORM_EPS = 1e-6


@spmd.local_map(
    in_types=(spmd.PartitionSpec("dp", "cp", None), None),
    out_types=(
        spmd.PartitionSpec("dp", "cp", None),
        spmd.PartitionSpec("dp", "cp", None),
    ),
)
def local_split_text_image(
    combined: torch.Tensor,
    text_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return combined[:, :text_seq_len], combined[:, text_seq_len:]


@spmd.local_map(
    in_types=(
        spmd.PartitionSpec(DP, CP, None, None),
        spmd.PartitionSpec(DP, None, None, None),
        spmd.PartitionSpec(DP, None, None, None),
    ),
    out_types=(
        spmd.PartitionSpec((DP, CP), None, None),
        spmd.PartitionSpec(DP, None, None),
        spmd.PartitionSpec(DP, None, None),
    ),
)
def _pack_attention_inputs(
    q_BLHK: torch.Tensor, k_BLHK: torch.Tensor, v_BLHV: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return q_BLHK.flatten(0, 1), k_BLHK.flatten(0, 1), v_BLHV.flatten(0, 1)


def _prepare_flux_attention_inputs(
    q_BLHK: torch.Tensor, k_BLHK: torch.Tensor, v_BLHV: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather K/V along sequence before packing to preserve sample boundaries."""
    # TODO: Use ContextParallelTransform once Flux supports more CP variants.
    cp_group = spmd_mesh_group(CP)
    if cp_group is not None:
        k_BLHK, v_BLHV = (
            spmd.redistribute(
                x_BLHD,
                cp_group,
                src=spmd.S(1),
                dst=spmd.R,
                backward_options={"op_dtype": x_BLHD.dtype},
            )
            for x_BLHD in (k_BLHK, v_BLHV)
        )
    return _pack_attention_inputs(q_BLHK, k_BLHK, v_BLHV)


@spmd.local_map(
    in_types=(spmd.PartitionSpec((DP, CP), None, None), None),
    out_types=spmd.PartitionSpec(DP, CP, None, None),
)
def _unpack_flux_attention_output(
    out_THV: torch.Tensor, batch_size: int
) -> torch.Tensor:
    return out_THV.unflatten(0, (batch_size, -1))


def _varlen_attention(
    inner_attention: VarlenInnerAttention,
    q_BLHK: Tensor,
    k_BLHK: Tensor,
    v_BLHV: Tensor,
    *,
    attention_metadata: VarlenAttentionMetadata,
) -> Tensor:
    q_THK, k_THK, v_THV = _prepare_flux_attention_inputs(q_BLHK, k_BLHK, v_BLHV)
    out_THV = inner_attention(
        q_THK, k_THK, v_THV, attention_metadata=attention_metadata
    )
    return _unpack_flux_attention_output(out_THV, q_BLHK.shape[0])


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1
    )
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


@kernel_override("flux_apply_rope")
def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate each channel pair of the queries and keys by its 2x2 RoPE matrix.

    Kernel contract:

    - Inputs: ``xq`` and ``xk`` ``[B, L, H, K]`` (bf16 in mixed-precision
      training; any strides). ``freqs_cis`` ``[B, L, 1, K / 2, 2, 2]`` from
      ``EmbedND``: one 2x2 matrix ``M = freqs_cis[b, l, 0, p]`` per token and
      channel pair, float32 as built, bf16 when FSDP casts the block inputs to
      the parameter dtype (the Flux recipes).
    - Outputs: contiguous tensors in the shapes and dtypes of ``xq`` and
      ``xk``. For each head and pair ``(x0, x1) = (x[..., 2p], x[..., 2p + 1])``,
      with ``x`` and ``M`` promoted to float32::

          out[..., 2p + i] = M[i, 0] * x0 + M[i, 1] * x1    (i = 0, 1)

      Both products are rounded to float32 before the float32 sum (no fused
      multiply-add); the sum is rounded once to the input dtype.
    - Backward: the gradients of ``xq`` and ``xk``. With ``g`` the output
      gradient promoted to float32, ``grad_x[..., 2p + j] = M[0, j] *
      g[..., 2p] + M[1, j] * g[..., 2p + 1]`` (the transpose), with the same
      float32 rounding, rounded once to the input dtype. ``freqs_cis`` is
      built from token positions and gets no gradient.
    """
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


class EmbedND(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        theta: int
        axes_dim: tuple

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.theta = config.theta
        self.axes_dim = config.axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )

        return emb.unsqueeze(2)


def timestep_embedding(t: Tensor, dim, max_period=10000, time_factor: float = 1000.0):
    """
    Creates sinusoidal timestep embeddings.

    Args:
        t (Tensor): A 1-D Tensor of N indices, one per batch element. These may be fractional.
        dim (int): The dimension of the output.
        max_period (int, optional): Controls the minimum frequency of the embeddings. Default is 10000.
        time_factor (float, optional): Scaling factor for time. Default is 1000.0.

    Returns:
        Tensor: An (N, D) Tensor of positional embeddings.
    """
    t = time_factor * t
    half = dim // 2
    with torch.device(t.device):
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        )

    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class MLPEmbedder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        in_layer: Linear.Config
        out_layer: Linear.Config
        in_dim: int
        hidden_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.in_layer = config.in_layer.build()
        self.silu = SiLU.Config().build()
        self.out_layer = config.out_layer.build()

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


@kernel_override("flux_qkv_split_qk_norm")
def _split_qkv_and_qk_norm(
    qkv: Tensor,
    query_weight_K: Tensor,
    key_weight_K: Tensor,
    *,
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Split the fused qkv projection into heads and RMS-normalize q and k.

    Kernel contract:

    - Inputs: ``qkv`` ``[B, L, 3 * H * K]`` (bf16 in mixed-precision training;
      in the single-stream blocks a strided view of ``linear1``'s output),
      channels ordered (q, k, v), then head, then K; ``query_weight_K`` and
      ``key_weight_K`` ``[K]``; ``H = num_heads``.
    - Outputs: ``q_BLHK``, ``k_BLHK``, ``v_BLHV``, each ``[B, L, H, K]`` in
      ``qkv``'s dtype. ``v_BLHV`` is its channels of ``qkv`` (a view in eager;
      a copy is allowed). ``q_BLHK`` is contiguous and equal to
      ``torch.nn.functional.rms_norm(q, (K,), query_weight_K, query_eps)``
      over K: statistics and normalization in float32, rounded once to the
      ``qkv`` dtype; ``k_BLHK`` likewise with ``key_weight_K`` and ``key_eps``.
    - Backward: the gradients of ``qkv`` and of both weights. The ``qkv``
      gradient is contiguous, with the q and k gradients (RMSNorm backward in
      float32 with the forward's ``rsqrt``, rounded once) and the incoming v
      gradient in the q, k and v channels. Each weight gradient is the
      float32 sum over B, L and H of the output gradient times the
      normalized input, rounded once to the weight dtype.
    """
    q_BLHK, k_BLHK, v_BLHV = rearrange(
        qkv, "B L (C H K) -> C B L H K", C=3, H=num_heads
    )
    q_BLHK = nn.functional.rms_norm(
        q_BLHK, (q_BLHK.shape[-1],), query_weight_K, query_eps
    )
    k_BLHK = nn.functional.rms_norm(k_BLHK, (k_BLHK.shape[-1],), key_weight_K, key_eps)
    return q_BLHK.to(v_BLHV), k_BLHK.to(v_BLHV), v_BLHV


class QKNorm(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        query_norm: RMSNorm.Config
        key_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.query_norm = config.query_norm.build()
        self.key_norm = config.key_norm.build()

    def forward(self, qkv: Tensor, *, num_heads: int) -> tuple[Tensor, Tensor, Tensor]:
        """Split ``qkv`` ``[B, L, 3 * H * K]`` into q, k, v heads; normalize q, k."""
        return _split_qkv_and_qk_norm(
            qkv,
            self.query_norm.weight,
            self.key_norm.weight,
            num_heads=num_heads,
            query_eps=self.query_norm.eps,
            key_eps=self.key_norm.eps,
        )


class SelfAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        qkv: Linear.Config
        proj: Linear.Config
        norm: QKNorm.Config
        num_heads: int = 8
        qkv_bias: bool = False
        inner_attention: VarlenInnerAttention.Config = field(
            default_factory=VarlenInnerAttention.Config
        )

    def __init__(self, config: Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.qkv = config.qkv.build()
        self.norm = config.norm.build()
        self.proj = config.proj.build()
        self.inner_attention = config.inner_attention.build()

    def forward(
        self, x: Tensor, pe: Tensor, *, attention_metadata: VarlenAttentionMetadata
    ) -> Tensor:
        q, k, v = self.norm(self.qkv(x), num_heads=self.num_heads)
        q, k = apply_rope(q, k, pe)
        x = _varlen_attention(
            self.inner_attention, q, k, v, attention_metadata=attention_metadata
        )
        x = rearrange(x, "B L H D -> B L (H D)")
        x = self.proj(x)
        return x


@dataclass
class ModulationOut:
    shift: Tensor
    scale: Tensor
    gate: Tensor


@kernel_override("flux_adaln_modulate")
def _adaln_modulate(x_BLD: Tensor, *, scale_B1D: Tensor, shift_B1D: Tensor) -> Tensor:
    """adaLN: ``(1 + scale) * layer_norm(x) + shift``, the norm without weight or bias.

    Kernel contract:

    - Inputs: ``x_BLD`` ``[B, L, D]`` (any strides), ``scale_B1D`` and
      ``shift_B1D`` ``[B, 1, D]`` (strided views of a modulation output), all
      in one dtype: bf16 in mixed-precision training.
    - Output: a contiguous ``[B, L, D]`` tensor in that dtype, computed as
      eager does, rounding to the input dtype after each step: ``n =
      layer_norm(x)`` (mean and biased variance over D in float32, ``(x -
      mean) * rsqrt(var + 1e-6)``, rounded once), ``a = 1 + scale``, ``m = a *
      n``, ``out = m + shift``.
    - Backward: the gradients of ``x_BLD``, ``scale_B1D`` and ``shift_B1D``.
      With ``g`` the output gradient: ``grad_shift = sum_L(g)``; ``grad_scale =
      sum_L(g * n)`` (product rounded to the input dtype); both sums
      accumulate in float32 and round once. ``grad_x`` is the layer-norm
      backward of ``g * a`` (rounded to the input dtype) with the float32 mean
      and ``rsqrt`` of the forward, rounded once.
    """
    norm_BLD = nn.functional.layer_norm(x_BLD, (x_BLD.shape[-1],), eps=_ADALN_NORM_EPS)
    return (1 + scale_B1D) * norm_BLD + shift_B1D


@kernel_override("flux_gated_residual")
def _gated_residual(x_BLD: Tensor, y_BLD: Tensor, *, gate_B1D: Tensor) -> Tensor:
    """Add a branch output to the residual stream, scaled by its adaLN gate.

    Kernel contract:

    - Inputs: ``x_BLD`` (the residual stream) and ``y_BLD`` (the branch
      output) ``[B, L, D]``, ``gate_B1D`` ``[B, 1, D]`` (a strided view of a
      modulation output), all in one dtype: bf16 in mixed-precision training.
    - Output: a contiguous ``[B, L, D]`` tensor ``x + gate * y`` in that dtype,
      the product rounded to it before the sum, the sum rounded once.
    - Backward: the gradients of all three inputs. With ``g`` the output
      gradient: ``grad_x = g``; ``grad_y = gate * g``, rounded to the input
      dtype; ``grad_gate = sum_L(g * y)``, the product rounded to the input
      dtype, the sum accumulated in float32 and rounded once.
    """
    return x_BLD + gate_B1D * y_BLD


class Modulation(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        lin: Linear.Config
        double: bool

    def __init__(self, config: Config):
        super().__init__()
        self.is_double = config.double
        self.multiplier = 6 if config.double else 3
        self.lin = config.lin.build()

    def forward(self, vec: Tensor) -> tuple[ModulationOut, ModulationOut | None]:
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(
            self.multiplier, dim=-1
        )

        return (
            ModulationOut(*out[:3]),
            ModulationOut(*out[3:]) if self.is_double else None,
        )


class DoubleStreamBlock(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hidden_size: int
        num_heads: int
        img_mod: Modulation.Config
        txt_mod: Modulation.Config
        img_attn: SelfAttention.Config
        txt_attn: SelfAttention.Config
        img_mlp_in: Linear.Config
        img_mlp_out: Linear.Config
        txt_mlp_in: Linear.Config
        txt_mlp_out: Linear.Config
        mlp_ratio: float = 4.0
        qkv_bias: bool = False
        inner_attention: VarlenInnerAttention.Config = field(
            default_factory=VarlenInnerAttention.Config
        )

    def __init__(self, config: Config):
        super().__init__()

        self.num_heads = config.num_heads
        self.hidden_size = config.hidden_size
        gelu_cfg = GELU.Config(approximate="tanh")

        self.img_mod = config.img_mod.build()
        self.img_attn = config.img_attn.build()

        self.img_mlp = Sequential(
            config.img_mlp_in.build(),
            gelu_cfg.build(),
            config.img_mlp_out.build(),
        )

        self.txt_mod = config.txt_mod.build()
        self.txt_attn = config.txt_attn.build()

        self.txt_mlp = Sequential(
            config.txt_mlp_in.build(),
            gelu_cfg.build(),
            config.txt_mlp_out.build(),
        )

        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        img: Tensor,
        txt: Tensor,
        vec: Tensor,
        pe: Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata,
    ) -> tuple[Tensor, Tensor]:
        @spmd.local_map(
            in_types=(
                spmd.PartitionSpec("dp", "cp", None, None),
                spmd.PartitionSpec("dp", "cp", None, None),
            ),
            out_types=spmd.PartitionSpec("dp", "cp", None, None),
        )
        def _local_concat_text_image_attention_states(
            text: torch.Tensor,
            image: torch.Tensor,
        ) -> torch.Tensor:
            return torch.cat((text, image), dim=1)

        img_mod1, img_mod2 = self.img_mod(vec)
        txt_mod1, txt_mod2 = self.txt_mod(vec)
        assert txt_mod2 is not None
        assert img_mod2 is not None

        # prepare image for attention
        img_modulated = _adaln_modulate(
            img, scale_B1D=img_mod1.scale, shift_B1D=img_mod1.shift
        )
        img_qkv = self.img_attn.qkv(img_modulated)
        img_q, img_k, img_v = self.img_attn.norm(img_qkv, num_heads=self.num_heads)

        # prepare txt for attention
        txt_modulated = _adaln_modulate(
            txt, scale_B1D=txt_mod1.scale, shift_B1D=txt_mod1.shift
        )
        txt_qkv = self.txt_attn.qkv(txt_modulated)
        txt_q, txt_k, txt_v = self.txt_attn.norm(txt_qkv, num_heads=self.num_heads)

        # run actual attention
        q = _local_concat_text_image_attention_states(txt_q, img_q)
        k = _local_concat_text_image_attention_states(txt_k, img_k)
        v = _local_concat_text_image_attention_states(txt_v, img_v)

        q, k = apply_rope(q, k, pe)
        attn = _varlen_attention(
            self.inner_attention, q, k, v, attention_metadata=attention_metadata
        )
        attn = rearrange(attn, "B L H D -> B L (H D)")

        txt_attn, img_attn = local_split_text_image(attn, txt.shape[1])

        # calculate the img blocks
        img = _gated_residual(img, self.img_attn.proj(img_attn), gate_B1D=img_mod1.gate)
        img = _gated_residual(
            img,
            self.img_mlp(
                _adaln_modulate(img, scale_B1D=img_mod2.scale, shift_B1D=img_mod2.shift)
            ),
            gate_B1D=img_mod2.gate,
        )

        # calculate the txt blocks
        txt = _gated_residual(txt, self.txt_attn.proj(txt_attn), gate_B1D=txt_mod1.gate)
        txt = _gated_residual(
            txt,
            self.txt_mlp(
                _adaln_modulate(txt, scale_B1D=txt_mod2.scale, shift_B1D=txt_mod2.shift)
            ),
            gate_B1D=txt_mod2.gate,
        )
        return img, txt


@kernel_override("flux_cat_attn_gelu")
def _cat_attn_and_gelu(attn_BLD: Tensor, mlp_BLF: Tensor) -> Tensor:
    """Concatenate the attention output with the tanh-GELU of the MLP input.

    Kernel contract:

    - Inputs: ``attn_BLD`` ``[B, L, D]`` and ``mlp_BLF`` ``[B, L, F]``, bf16 in
      mixed-precision training (``mlp_BLF`` is a strided view of ``linear1``'s
      output).
    - Output: a contiguous ``[B, L, D + F]`` tensor in the input dtype:
      ``out[..., :D] = attn_BLD`` and ``out[..., D:] = gelu(mlp_BLF)`` with the
      tanh approximation ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 *
      x^3)))``, computed in float32 (as ``torch.nn.functional.gelu(...,
      approximate="tanh")``) and rounded once to the input dtype.
    - Backward: ``grad_attn = grad_out[..., :D]``; ``grad_mlp`` is the GELU
      derivative at ``mlp_BLF`` times ``grad_out[..., D:]``, computed in float32
      (as ``aten.gelu_backward(..., approximate="tanh")``) and rounded once to
      the input dtype.
    """
    return torch.cat((attn_BLD, nn.functional.gelu(mlp_BLF, approximate="tanh")), dim=2)


class SingleStreamBlock(Module):
    """
    A DiT block with parallel linear layers as described in
    https://arxiv.org/abs/2302.05442 and adapted modulation interface.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hidden_size: int
        num_heads: int
        linear1: Linear.Config
        linear2: Linear.Config
        modulation: Modulation.Config
        norm: QKNorm.Config
        mlp_ratio: float = 4.0
        qk_scale: float | None = None
        inner_attention: VarlenInnerAttention.Config = field(
            default_factory=VarlenInnerAttention.Config
        )

    def __init__(self, config: Config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.num_heads = config.num_heads
        head_dim = config.hidden_size // config.num_heads
        self.scale = config.qk_scale or head_dim**-0.5

        self.mlp_hidden_dim = int(config.hidden_size * config.mlp_ratio)
        # qkv and mlp_in
        self.linear1 = config.linear1.build()
        # proj and mlp_out
        self.linear2 = config.linear2.build()

        self.norm = config.norm.build()

        self.hidden_size = config.hidden_size

        self.modulation = config.modulation.build()
        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        pe: Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata,
    ) -> Tensor:
        mod, _ = self.modulation(vec)
        x_mod = _adaln_modulate(x, scale_B1D=mod.scale, shift_B1D=mod.shift)
        qkv, mlp = torch.split(
            self.linear1(x_mod), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1
        )

        q, k, v = self.norm(qkv, num_heads=self.num_heads)

        # compute attention
        q, k = apply_rope(q, k, pe)
        attn = _varlen_attention(
            self.inner_attention, q, k, v, attention_metadata=attention_metadata
        )
        attn = rearrange(attn, "B L H D -> B L (H D)")

        # compute activation in mlp stream, cat again and run second linear layer
        output = self.linear2(_cat_attn_and_gelu(attn, mlp))
        return _gated_residual(x, output, gate_B1D=mod.gate)


class LastLayer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        linear: Linear.Config
        adaln_linear: Linear.Config
        hidden_size: int
        patch_size: int
        out_channels: int

    def __init__(self, config: Config):
        super().__init__()
        self.linear = config.linear.build()
        self.adaLN_modulation = Sequential(
            nn.SiLU(),
            config.adaln_linear.build(),
        )

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = _adaln_modulate(x, scale_B1D=scale[:, None, :], shift_B1D=shift[:, None, :])
        x = self.linear(x)
        return x
