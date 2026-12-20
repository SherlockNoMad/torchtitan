# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.distributed.kernel_override import kernel_override
from torchtitan.models.base.module import Module


@kernel_override("deepseek_v4_hc_split_sinkhorn")
def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split HC mixing logits into pre, post, and Sinkhorn-normalized comb weights.

    Kernel contract (M = hc_mult, C = (2 + M) * M), everything in float32:

    - Inputs: ``mixes`` ``[T, C]``, ``hc_scale`` ``[3]``, ``hc_base`` ``[C]``
      (the latter two are ``HcPre`` parameters).
    - Outputs, with ``a, b, c = mixes.split([M, M, M * M], -1)``:
      ``pre = sigmoid(a * hc_scale[0] + hc_base[:M]) + eps`` ``[T, M]``;
      ``post = 2 * sigmoid(b * hc_scale[1] + hc_base[M:2M])`` ``[T, M]``;
      ``comb`` ``[T, M, M]``: ``z = c.view(T, M, M) * hc_scale[2] +
      hc_base[2M:].view(M, M)``, then ``comb = softmax(z, -1) + eps``, a column
      normalization ``comb = comb / (comb.sum(-2, keepdim=True) + eps)``, then
      ``sinkhorn_iters - 1`` rounds of a row normalization (``sum(-1)``)
      followed by a column normalization (``sum(-2)``), each dividing by the
      sum plus ``eps``.
    - Backward: gradients for ``mixes`` ``[T, C]`` and for the parameters
      ``hc_scale`` ``[3]`` and ``hc_base`` ``[C]``, which sum over all T tokens.
    """
    pre, post, comb = mixes.split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
    comb = comb.unflatten(-1, (hc_mult, hc_mult))

    pre = (
        torch.sigmoid(
            pre * hc_scale[0] + hc_base[:hc_mult].view(*([1] * (pre.ndim - 1)), hc_mult)
        )
        + eps
    )
    post = 2 * torch.sigmoid(
        post * hc_scale[1]
        + hc_base[hc_mult : 2 * hc_mult].view(*([1] * (post.ndim - 1)), hc_mult)
    )
    comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(
        *([1] * (comb.ndim - 2)), hc_mult, hc_mult
    )

    # Same as the reference kernel: eps goes after the softmax, not in its denominator.
    # https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/kernel.py#L401
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


class HcSplitSinkhorn(Module):
    """Convert HC mix logits into pre, post, and combination weights."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hc_mult: int = 4
        sinkhorn_iters: int = 20
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.sinkhorn_iters = config.sinkhorn_iters
        self.eps = config.eps

    def forward(self, mixes, hc_scale, hc_base):
        """Split and normalize HC mixing logits.

        Args:
            mixes: HC logits of shape ``[B, L, (2 + hc_mult) * hc_mult]``.
            hc_scale: Scale tensor of shape ``[3]``.
            hc_base: Bias tensor of shape ``[(2 + hc_mult) * hc_mult]``.

        Returns:
            ``pre`` and ``post`` tensors of shape ``[T, hc_mult]`` and
            ``comb`` of shape ``[T, hc_mult, hc_mult]``.
        """
        return _hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            hc_mult=self.hc_mult,
            sinkhorn_iters=self.sinkhorn_iters,
            eps=self.eps,
        )


@kernel_override("deepseek_v4_hc_pre_mixes")
def _hc_pre_mixes(
    x: torch.Tensor, hc_fn: torch.Tensor, *, norm_eps: float
) -> torch.Tensor:
    """HC mixing logits: the projection of the RMS-normalized flattened branches.

    ``mixes = (x @ hc_fn.T) * rsqrt(mean(x * x, -1) + norm_eps)``

    Kernel contract (M = hc_mult, F = M * D, C = (2 + M) * M), everything in
    float32:

    - Inputs: ``x`` ``[T, F]``, the HC branches flattened and cast to float32
      by the caller; ``hc_fn`` ``[C, F]``, an ``HcPre`` parameter.
    - Output: ``mixes`` ``[T, C]``. The RMS scale multiplies the GEMM output
      (it is not applied to ``x`` first).
    - Backward: with ``r = rsqrt(mean(x * x, -1) + norm_eps)`` ``[T, 1]``,
      ``L = x @ hc_fn.T`` and ``g`` the output gradient:
      ``grad_x = (g * r) @ hc_fn - x * r**3 * sum(g * L, -1) / F`` ``[T, F]``
      and ``grad_hc_fn = (g * r).T @ x`` ``[C, F]``.
    """
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    return F.linear(x, hc_fn) * rsqrt


@kernel_override("deepseek_v4_hc_pre_reduce")
def _hc_pre_reduce(
    x: torch.Tensor, pre: torch.Tensor, *, out_dtype: torch.dtype
) -> torch.Tensor:
    """Weighted sum of the HC branches: ``y[t] = sum_m pre[t, m] * x[t, m]``.

    Kernel contract (M = hc_mult):

    - Inputs: ``x`` ``[T, M, D]``, the HC branches cast to float32 by the
      caller; ``pre`` ``[T, M]`` float32 (from ``HcSplitSinkhorn``).
    - Output: ``y`` ``[T, D]`` in ``out_dtype`` (the stream dtype, bf16 in
      mixed-precision training). Products and the sum over ``m`` are float32;
      the result is rounded once to ``out_dtype``.
    - Backward: with ``g`` the output gradient promoted to float32,
      ``grad_x[t, m] = pre[t, m] * g[t]`` ``[T, M, D]`` and
      ``grad_pre[t, m] = sum_d g[t, d] * x[t, m, d]`` ``[T, M]``, in float32.
    """
    return torch.sum(pre.unsqueeze(-1) * x, dim=-2).to(out_dtype)


class HcPre(Module):
    """Reduce HC branches before attention or FFN computation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hc_mult: int = 4
        dim: int
        sinkhorn_iters: int = 20
        eps: float = 1e-6
        norm_eps: float = 1e-6
        # The mixing runs in float32.
        preserve_dtype_params: tuple[str, ...] = ("hc_fn", "hc_base", "hc_scale")

    def __init__(self, config: Config):
        super().__init__()
        hc_mult = config.hc_mult
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * config.dim
        self.hc_mult = config.hc_mult
        self.norm_eps = config.norm_eps
        self.hc_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
        self.hc_base = nn.Parameter(torch.empty(mix_hc))
        self.hc_scale = nn.Parameter(torch.empty(3))
        self.sinkhorn = HcSplitSinkhorn.Config(
            hc_mult=config.hc_mult,
            sinkhorn_iters=config.sinkhorn_iters,
            eps=config.eps,
        ).build()

    def forward(self, x):
        """Project multi-branch hidden states into a single branch.

        Args:
            x: Hidden states of shape ``[T, hc_mult, D]``.

        Returns:
            Tuple ``(y, post, comb)`` where ``y`` has shape ``[T, D]`` and
            ``post``/``comb`` are consumed by ``HcPost``.
        """
        shape, dtype = x.size(), x.dtype
        x = x.flatten(-2).float()
        mixes = _hc_pre_mixes(x, self.hc_fn.float(), norm_eps=self.norm_eps)
        pre, post, comb = self.sinkhorn(
            mixes.float(), self.hc_scale.float(), self.hc_base.float()
        )
        return _hc_pre_reduce(x.view(shape), pre, out_dtype=dtype), post, comb


@kernel_override("deepseek_v4_hc_post")
def _hc_post(
    x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """HC post mixing: ``y[t, j] = post[t, j] * x[t] + sum_i comb[t, i, j] * residual[t, i]``.

    Kernel contract (M = hc_mult):

    - Inputs: ``x`` ``[T, D]`` and ``residual`` ``[T, M, D]`` in the stream
      dtype (bf16 in mixed-precision training); ``post`` ``[T, M]`` and
      ``comb`` ``[T, M, M]`` in float32 (from ``HcPre``).
    - Output: ``[T, M, D]`` in ``x.dtype``. Both products and the sum over
      ``i`` are float32 (the bf16 operands are promoted exactly), the two
      terms are added in float32, and the result is rounded once to
      ``x.dtype``.
    - Backward: gradients for all four inputs. With ``g`` the output gradient
      promoted to float32: ``grad_x[t] = sum_j post[t, j] * g[t, j]`` and
      ``grad_residual[t, i] = sum_j comb[t, i, j] * g[t, j]``, each summed in
      float32 and rounded once to its input's dtype;
      ``grad_post[t, j] = sum_d g[t, j, d] * x[t, d]`` and
      ``grad_comb[t, i, j] = sum_d g[t, j, d] * residual[t, i, d]`` in
      float32.
    """
    # Sum over the residual's branch axis i: dim 1 of the [T, M, M, D] product
    # (dim 2 in the reference's [B, S, M, M, D] layout).
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(
        comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=1
    )
    return y.type_as(x)


class HcPost(Module):
    """Expand a single-branch output back to HC branches with residual mixing."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()

    def forward(self, x, residual, post, comb):
        """Apply HC post mixing.

        Args:
            x: Single-branch output of shape ``[T, D]``.
            residual: Residual branches of shape ``[T, hc_mult, D]``.
            post: Post weights of shape ``[T, hc_mult]``.
            comb: Branch combination weights of shape ``[T, hc_mult, hc_mult]``.

        Returns:
            Hidden states of shape ``[T, hc_mult, D]``.
        """
        return _hc_post(x, residual, post, comb)


class HcHead(Module):
    """Merge final HC branches before the output norm and LM head."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hc_mult: int = 4
        dim: int
        norm_eps: float = 1e-6
        eps: float = 1e-6
        # The mixing runs in float32.
        preserve_dtype_params: tuple[str, ...] = ("hc_fn", "hc_base", "hc_scale")

    def __init__(self, config: Config):
        super().__init__()
        hc_dim = config.hc_mult * config.dim
        self.norm_eps = config.norm_eps
        self.eps = config.eps
        self.hc_fn = nn.Parameter(
            torch.empty(config.hc_mult, hc_dim, dtype=torch.float32)
        )
        self.hc_base = nn.Parameter(torch.empty(config.hc_mult, dtype=torch.float32))
        self.hc_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

    def forward(self, x):
        """Merge HC branches.

        Args:
            x: Hidden states of shape ``[T, hc_mult, D]``.

        Returns:
            Hidden states of shape ``[T, D]``.
        """
        shape, dtype = x.size(), x.dtype
        x = x.flatten(-2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x, self.hc_fn.float()) * rsqrt
        pre = torch.sigmoid(mixes * self.hc_scale + self.hc_base) + self.eps
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2)
        return y.to(dtype)
